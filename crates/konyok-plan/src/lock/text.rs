// SPDX-License-Identifier: Apache-2.0

//! Task W2-03 (H): the text of `plan.lock`.

use crate::plan::Plan;
use konyok_ir::Graph;

/// W2-03. One line per step: `<kernel id> <root node name> <class>`, each ending with `\n`.
pub fn text(p: &Plan, g: &Graph) -> String {
    p.steps
        .iter()
        .map(|s| {
            let root = &g.nodes[s.m.root as usize].name;
            format!("{} {} {:?}\n", s.kernel.id(), root, p.class)
        })
        .collect()
}
