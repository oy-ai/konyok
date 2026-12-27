// SPDX-License-Identifier: Apache-2.0

//! M1-21 (H). Value numbering (latest binding).

use std::collections::HashMap;

use crate::resolved::FlatNode;
use crate::schema::INPUTS;
use konyok_core::{Error, Result};

/// M1-21. Fill `in_vals` / `out_vals` of every node (cleared first). Value `0` is the input,
/// `tokens` (or `image` in a vision graph: [`crate::schema::INPUTS`], expansion binds one);
/// each written name gets the next id (1, 2, ...) in node order, outs left to right. With N
/// outs in all, the extra inputs a language-model graph READS follow the written values in the
/// order `media`, `media_pos`: both read → N + 1, N + 2; only one read → it is N + 1 (NV2; N07
/// re-spec: an unread input takes no id, so no value stays unwritten). A graph that reads neither
/// keeps its numbering. An in reads the latest id of its name; an undefined name → error
/// naming the node id, its layer and the name. Writing a reserved input → error. Ins are resolved before the node's outs are assigned, so
/// `{in: x, out: x}` reads the previous `x`. All errors are `Error::Format`.
pub fn ssa(nodes: &mut [FlatNode]) -> Result<()> {
    for n in nodes.iter_mut() {
        n.in_vals.clear();
        n.out_vals.clear();
    }
    let mut latest: HashMap<String, u32> = INPUTS.iter().map(|n| (n.to_string(), 0)).collect();
    let n_out = nodes.iter().map(|n| n.outs.len()).sum::<usize>();
    let n_out = u32::try_from(n_out).map_err(|_| Error::Format("too many values".into()))?;
    let read = |name: &str| nodes.iter().any(|n| n.ins.iter().any(|i| i == name));
    let mut id = n_out;
    for name in ["media", "media_pos"] {
        if read(name) {
            id += 1;
            latest.insert(name.to_string(), id);
        }
    }
    let mut next: u32 = 1;
    for n in nodes.iter_mut() {
        let mut in_vals = Vec::with_capacity(n.ins.len());
        for name in &n.ins {
            match latest.get(name) {
                Some(&id) => in_vals.push(id),
                None => {
                    return Err(Error::Format(format!(
                        "node '{}' (layer {}): undefined name '{}'",
                        n.id,
                        layer_str(n.layer),
                        name
                    )));
                }
            }
        }
        let mut out_vals = Vec::with_capacity(n.outs.len());
        for name in &n.outs {
            if INPUTS.contains(&name.as_str()) {
                return Err(Error::Format(format!(
                    "node '{}' (layer {}): cannot write read-only '{name}'",
                    n.id,
                    layer_str(n.layer)
                )));
            }
            latest.insert(name.clone(), next);
            out_vals.push(next);
            next += 1;
        }
        n.in_vals = in_vals;
        n.out_vals = out_vals;
    }
    Ok(())
}

fn layer_str(layer: Option<u32>) -> String {
    layer.map_or_else(|| "-".to_owned(), |l| l.to_string())
}
