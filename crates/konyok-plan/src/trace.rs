// SPDX-License-Identifier: Apache-2.0

//! Task P02 (H): the text of a tiling (gate `trace`, `mdf explain --plan`).

use crate::Step;
use konyok_ir::Graph;

/// P02. One line per step: `<kernel id> <nodes>` where `<nodes>` is the match's nodes in match
/// order, each `n<id>:<node name>`, `,`-joined; every line ends with `\n`.
///
/// ```text
/// k_ffn n5:down,n4:glu,n2:gate,n3:up
/// ```
pub fn text(steps: &[Step], g: &Graph) -> String {
    let mut out = String::new();
    for s in steps {
        let nodes: Vec<String> =
            s.m.nodes
                .iter()
                .map(|m| format!("n{}:{}", m.id, g.nodes[m.id as usize].name))
                .collect();
        out += &format!("{} {}\n", s.kernel.id(), nodes.join(","));
    }
    out
}
