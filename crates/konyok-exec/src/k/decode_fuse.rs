// SPDX-License-Identifier: Apache-2.0

//! Decode small-op fusion: the `rms_norm → rope` and `rms_norm → rope → kv_append` chains of a
//! step run in one dispatch instead of one per op. The patterns sit above the single-op kernels
//! (`k_rms_norm`, `k_rope`, `k_kv_append`) with a higher rank, so the maximal-munch tiler takes
//! them wherever the chain closes (every inner value read only inside the chain); everywhere
//! else the single-op kernels still serve the ops. Each link runs the single-op kernel of its
//! brick in graph order, so the numerics are bit-identical to the unfused tiling, and
//! `fusion.disable` on the kernel id restores the unfused steps.

use crate::eager::cx::node;
use crate::k::kv_append::K_KV_APPEND;
use crate::k::norm::K_RMS_NORM;
use crate::k::rope::K_ROPE;
use konyok_core::{Error, Result};
use konyok_ir::kernel::{LoadCx, Prep, Ran, RunCx};
use konyok_ir::{Graph, Kernel, MNode, Match, Pat, SelectCx};

eager_kernels! {
    NORM_ROPE = "k_norm_rope", PAT_NORM_ROPE, 1, false, None;
    NORM_ROPE_KV = "k_norm_rope_kv", PAT_NORM_ROPE_KV, 2, false, None;
}

/// The `rms_norm` link of the fused chains (one input).
const NORM: Pat = Pat::Op {
    brick: "rms_norm",
    args: &[Pat::Any("in0")],
    bind: "rms_norm",
    export: false,
};

/// `rope(rms_norm(x))`: the norm and the rotation in one dispatch.
const PAT_NORM_ROPE: Pat = Pat::Op {
    brick: "rope",
    args: &[NORM],
    bind: "rope",
    export: false,
};

/// `kv_append(rope(rms_norm(k)), v)`: the norm, the rotation and the cache write in one dispatch.
const PAT_NORM_ROPE_KV: Pat = Pat::Op {
    brick: "kv_append",
    args: &[
        Pat::Op {
            brick: "rope",
            args: &[NORM],
            bind: "rope",
            export: false,
        },
        Pat::Any("in1"),
    ],
    bind: "kv_append",
    export: false,
};

/// The input binding names a single-op pattern binds (`eager::cx::single`).
const INPUT_NAMES: [&str; 4] = ["in0", "in1", "in2", "in3"];

/// One link of a fused chain: the single-op kernel's match and its prepared state.
struct Link {
    matched: Match,
    prep: Prep,
}

/// The single-op kernel of a brick of the fused chains.
fn sub_kernel(op: &str) -> Result<&'static dyn Kernel> {
    match op {
        "rms_norm" => Ok(&K_RMS_NORM),
        "rope" => Ok(&K_ROPE),
        "kv_append" => Ok(&K_KV_APPEND),
        other => Err(Error::Internal(format!("not fusable: {other}"))),
    }
}

/// The fused match's nodes as the single-op matches they stand for, in run order: a pattern's
/// nodes come root first, so the chain runs reversed.
fn chain(matched: &Match, graph: &Graph) -> Result<Vec<(&'static dyn Kernel, Match)>> {
    let mut out = Vec::new();
    for mn in matched.nodes.iter().rev() {
        let link_node = node(graph, mn.id)?;
        out.push((
            sub_kernel(link_node.op)?,
            Match {
                root: mn.id,
                nodes: vec![MNode {
                    bind: link_node.op,
                    id: mn.id,
                    export: false,
                }],
                vals: link_node
                    .ins
                    .iter()
                    .enumerate()
                    .map(|(index, &value)| (INPUT_NAMES[index], value))
                    .collect(),
            },
        ));
    }
    Ok(out)
}

/// The chain serves the call only when every link's own kernel serves it.
fn guard(_kernel: &K, matched: &Match, context: &SelectCx<'_>) -> bool {
    chain(matched, context.g)
        .is_ok_and(|links| links.iter().all(|(kernel, sm)| kernel.guard(sm, context)))
}

/// Prepare every link of the chain with its own kernel.
fn prepare(_kernel: &K, matched: &Match, load: &mut LoadCx<'_>) -> Result<Prep> {
    let mut links = Vec::new();
    for (kernel, sm) in chain(matched, load.g)? {
        let prep = kernel.prepare(&sm, load)?;
        links.push(Link { matched: sm, prep });
    }
    Ok(Prep(Box::new(links)))
}

/// Run the links in graph order; a link that declines the call declines the chain with it.
fn run(_kernel: &K, _matched: &Match, prep: &Prep, context: &mut RunCx<'_, '_>) -> Result<Ran> {
    let links = prep
        .0
        .downcast_ref::<Vec<Link>>()
        .ok_or_else(|| Error::Internal("k_norm_rope: foreign prep".into()))?;
    for link in links {
        let link_node = node(context.g, link.matched.root)?;
        let ran = sub_kernel(link_node.op)?.run(&link.matched, &link.prep, context)?;
        if ran == Ran::Declined {
            return Ok(Ran::Declined);
        }
    }
    Ok(Ran::Done)
}

#[cfg(test)]
mod tests {
    use super::*;
    use konyok_ir::kernel::{Backend, Numerics};
    use konyok_ir::ty::{Attrs, Sig, VKind, VTy, Value};
    use konyok_ir::{CallClass, SeqBucket, TBucket};
    use konyok_mdf::resolved::{AttrVal, Val};
    use std::collections::BTreeSet;

    /// The kernels the tiler chooses between: the three single-op kernels and the two chains.
    fn kernels() -> Vec<&'static dyn Kernel> {
        vec![
            &crate::k::norm::K_RMS_NORM,
            &crate::k::rope::K_ROPE,
            &crate::k::kv_append::K_KV_APPEND,
            &NORM_ROPE,
            &NORM_ROPE_KV,
        ]
    }

    /// The decode call class: one row, one sequence, nothing special.
    fn decode() -> CallClass {
        CallClass {
            t: TBucket::One,
            seqs: SeqBucket::One,
            tapped: false,
            adapters: false,
            chain: false,
            replay: false,
        }
    }

    /// An activation value.
    fn act() -> VTy {
        VTy::new(VKind::Act, &[])
    }

    /// One node of a test graph: brick `op`, reading values `ins`, writing value `out`.
    fn node(op: &'static str, name: &str, ins: &[u32], out: u32, attrs: Attrs) -> konyok_ir::Node {
        konyok_ir::Node {
            op,
            name: name.into(),
            layer: None,
            ins: ins.to_vec(),
            outs: vec![out],
            attrs,
            sig: Sig {
                outs: vec![act()],
                weights: vec![],
                state: None,
            },
            w: vec![],
            state_id: None,
            state: None,
        }
    }

    /// The attrs `k_rope`'s guard accepts: a kind, a rotation width and a base.
    fn rope_attrs() -> Attrs {
        Attrs(vec![
            (
                "kind".to_string(),
                AttrVal::Val(Val::Str("neox".to_string())),
            ),
            ("n_rot".to_string(), AttrVal::Val(Val::Int(64))),
            ("theta".to_string(), AttrVal::Val(Val::Float(10000.0))),
        ])
    }

    /// `kv_append(rope(rms_norm(k)), v)`: values 0 = k and 1 = v, then one value per node.
    fn chain_graph() -> Graph {
        Graph {
            nodes: vec![
                node("rms_norm", "norm", &[0], 2, Attrs::default()),
                node("rope", "rope", &[2], 3, rope_attrs()),
                node("kv_append", "kv_append", &[3, 1], 4, Attrs::default()),
            ],
            vals: vec![
                Value {
                    ty: act(),
                    src: None,
                },
                Value {
                    ty: act(),
                    src: None,
                },
                Value {
                    ty: act(),
                    src: Some(0),
                },
                Value {
                    ty: act(),
                    src: Some(1),
                },
                Value {
                    ty: act(),
                    src: Some(2),
                },
            ],
            ..Default::default()
        }
    }

    /// `rope(rms_norm(x))`: the chain without the cache write, its output read outside it.
    fn norm_rope_graph() -> Graph {
        Graph {
            nodes: vec![
                node("rms_norm", "norm", &[0], 1, Attrs::default()),
                node("rope", "rope", &[1], 2, rope_attrs()),
            ],
            vals: vec![
                Value {
                    ty: act(),
                    src: None,
                },
                Value {
                    ty: act(),
                    src: Some(0),
                },
                Value {
                    ty: act(),
                    src: Some(1),
                },
            ],
            ..Default::default()
        }
    }

    /// The kernel ids of the steps of the tiling of `graph` with the kernels `off` excluded, in
    /// run order.
    fn tiled(graph: &Graph, off: &[&str]) -> Result<Vec<&'static str>> {
        let select = SelectCx {
            g: graph,
            class: decode(),
            numerics: Numerics::Exact,
            backend: Backend::Burn,
            caps: None,
        };
        let off: BTreeSet<&str> = off.iter().copied().collect();
        Ok(konyok_plan::fuse::tile(graph, &kernels(), &select, &off)?
            .iter()
            .map(|step| step.kernel.id())
            .collect())
    }

    /// The maximal-munch tiler takes the fused chain where it closes: `k_norm_rope_kv` for
    /// `kv_append(rope(rms_norm(k)), v)` and `k_norm_rope` for `rope(rms_norm(x))` alone.
    #[test]
    fn decode_fuse_tiles_the_chain() -> Result<()> {
        let chain = chain_graph();
        assert_eq!(tiled(&chain, &[])?, vec!["k_norm_rope_kv"]);
        let alone = norm_rope_graph();
        assert_eq!(tiled(&alone, &[])?, vec!["k_norm_rope"]);
        Ok(())
    }

    /// With the fused kernel ids in `fusion.disable`, the single-op kernels serve the three ops.
    #[test]
    fn decode_fuse_disabled_falls_back() -> Result<()> {
        let chain = chain_graph();
        assert_eq!(
            tiled(&chain, &["k_norm_rope", "k_norm_rope_kv"])?,
            vec!["k_rms_norm", "k_rope", "k_kv_append"]
        );
        Ok(())
    }
}
