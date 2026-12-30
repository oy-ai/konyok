// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Andrei Iashchak and oy-ai contributors

//! Host helpers several lifts of this directory share: reading a match's nodes, attributes and
//! weights at load time, and the prepared state, tap and cache plumbing of a forward call.

use crate::eager::cx::{Parts, Pass, bound, float, node, text, weight};
use crate::eager::lightops::OpsMode;
use crate::eager::vals::Dyn;
use crate::seams;
use burn::tensor::Tensor;
use konyok_core::{Error, Result};
use konyok_graph::{AdapterSegment, Linear, MemoKey, SequenceCache};
use konyok_ir::Match;
use konyok_ir::kernel::{Prep, Ran};
use konyok_ir::ty::{Attrs, Dim, Graph, Node, ValId};
use konyok_mdf::resolved::{AttrVal, Val};
use konyok_ops::tensor::HadamardArgs;

/// The fused producer kernels may run: the tensor op path, no tap.
pub(crate) fn prologue(pass: &Pass<'_, '_>) -> bool {
    pass.ops.mode == OpsMode::Tensor && !pass.tapping
}

/// The load-time state `lift` prepared.
pub(crate) fn prepared<'p, State: 'static>(prep: &'p Prep, lift: &str) -> Result<&'p State> {
    prep.0
        .downcast_ref()
        .ok_or_else(|| Error::Internal(format!("{lift}: foreign prep")))
}

/// The node the match binds as `bind`.
pub(crate) fn bound_node<'g>(graph: &'g Graph, found: &Match, bind: &str) -> Result<&'g Node> {
    node(graph, bound(found, bind)?)
}

/// Whether the node bound as `bind` names the function `function` in its attribute `name`: a lift
/// computes one function, so its guard declines a graph that asks for another one. A pattern
/// without that node passes.
pub(crate) fn computes(
    graph: &Graph,
    found: &Match,
    bind: &str,
    name: &str,
    function: &str,
) -> bool {
    bound(found, bind).is_err()
        || bound_node(graph, found, bind)
            .and_then(|step| text(&step.attrs, name))
            .is_ok_and(|named| named == function)
}

/// The weight index of `slot` of the node `lift`'s match binds as `bind`.
pub(crate) fn slot_weight(
    lift: &str,
    graph: &Graph,
    found: &Match,
    bind: &str,
    slot: &str,
) -> Result<u32> {
    weight(bound_node(graph, found, bind)?, slot)?
        .ok_or_else(|| Error::Internal(format!("{lift}: {bind} has no {slot:?}")))
}

/// The weight index of `slot` of `node`, which the lift cannot run without.
pub(crate) fn node_weight(node: &Node, slot: &str) -> Result<u32> {
    weight(node, slot)?.ok_or_else(|| Error::Internal(format!("{}: weight unbound", node.name)))
}

/// Refuses a linear with a bound bias `b`: the lifts run none.
pub(crate) fn refuse_bias(lift: &str, graph: &Graph, found: &Match, binds: &[&str]) -> Result<()> {
    for bind in binds {
        if matches!(weight(bound_node(graph, found, bind)?, "b"), Ok(Some(_))) {
            return Err(Error::Unsupported(format!(
                "{lift}: {bind} has a bound bias"
            )));
        }
    }
    Ok(())
}

/// Refuses a bound bias on any of `linears`.
pub(crate) fn refuse_biases(lift: &str, linears: &[&Node]) -> Result<()> {
    let biased = |node: &&Node| matches!(weight(node, "b"), Ok(Some(_)));
    if linears.iter().any(biased) {
        return Err(Error::Unsupported(format!("{lift}: a bound bias")));
    }
    Ok(())
}

/// The number attr `key`, `default` when the node carries none.
pub(crate) fn float_or(attrs: &Attrs, key: &str, default: f64) -> Result<f64> {
    attrs.get(key).map_or(Ok(default), |_| float(attrs, key))
}

/// The bool attr `key` is present and true.
pub(crate) fn flag(attrs: &Attrs, key: &str) -> bool {
    matches!(attrs.get(key), Some(AttrVal::Val(Val::Bool(true))))
}

/// The rope attr `sections`, zero-filled to four entries.
pub(crate) fn rope_sections(attrs: &Attrs) -> Option<[u32; 4]> {
    let Some(AttrVal::Val(Val::List(listed))) = attrs.get("sections") else {
        return None;
    };
    let mut sections = [0u32; 4];
    for (section, value) in sections.iter_mut().zip(listed) {
        *section = value.as_f64().map_or(0, |rows| rows as u32);
    }
    Some(sections)
}

/// The last dim of `value` where it is a constant.
pub(crate) fn constant_width(graph: &Graph, value: Option<&ValId>) -> Option<usize> {
    match graph.vals.get(*value? as usize)?.ty.dims.last()? {
        Dim::C(width) => Some(*width as usize),
        _ => None,
    }
}

/// The width of `node`'s first input.
pub(crate) fn input_width(graph: &Graph, node: &Node) -> Result<usize> {
    constant_width(graph, node.ins.first())
        .ok_or_else(|| Error::Internal(format!("{}: no constant last dim", node.name)))
}

/// The width of `node`'s first output.
pub(crate) fn output_width(graph: &Graph, node: &Node) -> Result<usize> {
    constant_width(graph, node.outs.first())
        .ok_or_else(|| Error::Internal(format!("{}: no constant last dim", node.name)))
}

/// The declared length of `node`'s weight `slot` (0 when the signature lacks it).
pub(crate) fn declared_len(node: &Node, slot: &str) -> usize {
    let declared = node.sig.weights.iter().find(|weight| weight.slot == slot);
    declared
        .and_then(|weight| weight.shape.first().copied())
        .unwrap_or(0) as usize
}

/// The cache of sequence `index`: a verify chain keeps every position in the first one.
pub(crate) fn seq_cache<'x, 'c>(
    caches: &'x mut [&'c mut dyn SequenceCache],
    chain: bool,
    index: usize,
) -> Result<&'x mut (dyn SequenceCache + 'c)> {
    caches
        .get_mut(if chain { 0 } else { index })
        .map(|cache| &mut **cache)
        .ok_or_else(|| Error::Internal(format!("no cache for sequence {index}")))
}

/// Writes the version value of a `kv_append` that declares one (`ver: true`).
pub(crate) fn put_kv_version(px: &mut Parts<'_, '_>, append: &Node) -> Result<()> {
    if append.outs.is_empty() {
        return Ok(());
    }
    let version = seams::kv_version(px.pass.seqs);
    px.output(append, 0, Dyn::Ids(vec![version]))
}

/// Where a block writes back the values its composed path computes, by name.
pub(crate) type RowTap<'t> = &'t mut dyn FnMut(&str, &Tensor<2>) -> Result<()>;

/// The linear that ends a block: the memo key of its input and the adapters of the step's rows.
pub(crate) struct Projection<'a> {
    pub linear: &'a Linear,
    pub adapters: &'a [AdapterSegment],
    pub key: MemoKey,
}

impl Projection<'_> {
    /// Projects `rows` and writes them as `root`'s output.
    pub(crate) fn write(
        &self,
        px: &mut Parts<'_, '_>,
        root: &Node,
        rows: Tensor<2>,
    ) -> Result<Ran> {
        let projected = self
            .linear
            .forward(rows, self.adapters, px.pass.memo, self.key)?;
        px.output(root, 0, Dyn::A2(projected))?;
        Ok(Ran::Done)
    }

    /// [`Self::write`] of rows a fused kernel already carried through this linear's Hadamard:
    /// `transformed` is the linear's transformed input.
    pub(crate) fn write_transformed(
        &self,
        px: &mut Parts<'_, '_>,
        root: &Node,
        (rows, transformed): (Tensor<2>, Tensor<2>),
    ) -> Result<Ran> {
        self.linear
            .memoize_input(px.pass.memo, self.key, transformed)?;
        self.write(px, root, rows)
    }

    /// The device Hadamard a fused producer applies for this linear, where the
    /// fused kernels may run.
    pub(crate) fn hadamard(&self, pass: &Pass<'_, '_>) -> Option<HadamardArgs> {
        self.linear
            .device_hadamard()
            .filter(|_| prologue(pass))
    }
}
