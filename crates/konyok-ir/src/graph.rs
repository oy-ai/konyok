// SPDX-License-Identifier: Apache-2.0

//! Task I05 (H): graph queries.

use crate::ty::{Graph, NodeId};
use smallvec::SmallVec;

/// I05. Per value (index = `ValId`, `g.vals.len()` entries): the nodes that read it, ascending,
/// each once (a node reading a value twice is listed once).
pub fn readers(g: &Graph) -> Vec<SmallVec<[NodeId; 4]>> {
    let mut out = vec![SmallVec::new(); g.vals.len()];
    for (id, n) in g.nodes.iter().enumerate() {
        let id = NodeId::try_from(id).unwrap_or(NodeId::MAX);
        for &v in &n.ins {
            if let Some(r) = out.get_mut(v as usize).filter(|r| r.last() != Some(&id)) {
                r.push(id);
            }
        }
    }
    out
}
