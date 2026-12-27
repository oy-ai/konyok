// SPDX-License-Identifier: Apache-2.0

//! Task I06 (H): pattern matching.

use crate::pat::{MNode, Match, Pat};
use crate::ty::{BitSet, Graph, NodeId, ValId};

/// I06. Match `p` with its top node at `root` (structure only; outside readers are the
/// tiler's business). `None` when it does not match.
///
/// - `Op` at node `n`: `n` not in `used` and not already in this match, `op == brick`,
///   `args.len() == ins.len()` (a last arg `Rest`: `ins.len() >= args.len() - 1`, the further
///   inputs unbound), and `args[j]` matches at value `ins[j]`, left to right, depth first.
///   `Op` at a value: the value has a writer and `Op` matches at the writer. `Rest` elsewhere:
///   no match.
/// - `Any(x)` at a value: binds `x`; a second `Any(x)` must see the same value.
/// - `Opt(q)` at a value: `q` if it matches there (its nodes and binds join), else nothing.
///   No backtracking: once `q` matched, a later failure fails the whole match.
/// - `Fan(b)` (top only; elsewhere: no match): `root` has op `b`, is not used and has an input;
///   nodes = `root` then every other unused node of op `b` with the same `ins[0]`, ascending,
///   all with `bind == b`, `export == true`; `vals == [("in", ins[0])]`.
pub fn find(g: &Graph, p: &Pat, root: NodeId, used: &BitSet) -> Option<Match> {
    let mut st = St::default();
    match *p {
        Pat::Fan(b) => fan(g, b, root, used),
        Pat::Op { .. } => {
            let ok = at_node(g, p, root, used, &mut st);
            ok.then_some(Match {
                root,
                nodes: st.nodes,
                vals: st.vals,
            })
        }
        Pat::Any(_) | Pat::Opt(_) | Pat::Rest => None,
    }
}

/// The nodes and binds of a match in progress.
#[derive(Default)]
struct St {
    nodes: Vec<MNode>,
    vals: Vec<(&'static str, ValId)>,
}

/// `p` (an `Op`) at node `n`.
fn at_node(g: &Graph, p: &Pat, n: NodeId, used: &BitSet, st: &mut St) -> bool {
    let Pat::Op {
        brick,
        args,
        bind,
        export,
    } = *p
    else {
        return false;
    };
    let Some(node) = g.nodes.get(n as usize) else {
        return false;
    };
    let free = !used.get(n as usize).copied().unwrap_or(false);
    if !free
        || st.nodes.iter().any(|m| m.id == n)
        || node.op != brick
        || !match args.split_last() {
            Some((Pat::Rest, head)) => node.ins.len() >= head.len(),
            _ => args.len() == node.ins.len(),
        }
    {
        return false;
    }
    st.nodes.push(MNode {
        bind,
        id: n,
        export,
    });
    let last = args.len().saturating_sub(1);
    args.iter()
        .zip(&node.ins)
        .enumerate()
        .all(|(j, (a, &v))| (j == last && *a == Pat::Rest) || at_val(g, a, v, used, st))
}

/// `p` at value `v`.
fn at_val(g: &Graph, p: &Pat, v: ValId, used: &BitSet, st: &mut St) -> bool {
    match *p {
        Pat::Op { .. } => match g.vals.get(v as usize).and_then(|x| x.src) {
            Some(w) => at_node(g, p, w, used, st),
            None => false,
        },
        Pat::Any(x) => match st.vals.iter().find(|e| e.0 == x) {
            Some(&(_, old)) => old == v,
            None => {
                st.vals.push((x, v));
                true
            }
        },
        Pat::Opt(q) => {
            let (nn, nv) = (st.nodes.len(), st.vals.len());
            if !at_val(g, q, v, used, st) {
                st.nodes.truncate(nn);
                st.vals.truncate(nv);
            }
            true
        }
        Pat::Fan(_) | Pat::Rest => false,
    }
}

/// `Fan(b)` with its top node at `root`.
fn fan(g: &Graph, b: &'static str, root: NodeId, used: &BitSet) -> Option<Match> {
    let is_free = |n: NodeId| !used.get(n as usize).copied().unwrap_or(false);
    let r = g.nodes.get(root as usize)?;
    let &x = r.ins.first()?;
    if r.op != b || !is_free(root) {
        return None;
    }
    let mut nodes = vec![MNode {
        bind: b,
        id: root,
        export: true,
    }];
    for (i, n) in g.nodes.iter().enumerate() {
        let id = NodeId::try_from(i).ok()?;
        if id != root && n.op == b && n.ins.first() == Some(&x) && is_free(id) {
            nodes.push(MNode {
                bind: b,
                id,
                export: true,
            });
        }
    }
    Some(Match {
        root,
        nodes,
        vals: vec![("in", x)],
    })
}
