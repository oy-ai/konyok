// SPDX-License-Identifier: Apache-2.0

//! CONTRACT (O; H tasks never edit this file). The types behind `konyok_ir::kernel::{RunCx, LoadCx}::x`
//! for the eager executor: [`Eager`] (one forward call) and [`Loader`] (load time), the borrowed
//! view [`Parts`] / [`Pass`] a kernel works with, and small helpers every kernel uses.
//!
//! Conventions every eager kernel follows:
//! * inputs are `parts.vals[node.ins[j]]`, outputs go to `parts.vals[node.outs[j]]` ([`Parts::put`]);
//! * a linear keys its input transform by the input value ([`memo_key`]), so linears reading one
//!   value share one transform (today's `MemoKey::new(slot, "attn_in")`);
//! * a node with state uses cache slot [`cache_slot`]: one slot per state, numbered once by
//!   `konyok_ir::build::state_slots`; `pass.seqs[i].slot` is the index of sequence `i`'s cache in
//!   `pass.caches` ([`Pass::cache`]);
//! * the sequence cache owns every state: a kernel keeps no history of its own. Rows are read and
//!   appended through [`Pass::rows`], K/V through [`Pass::cache`]; recurrent state is read by
//!   [`Pass::recurrent`] and written by [`Pass::set_recurrent`], always with new tensors (a
//!   snapshot is a clone of the handles), which also records it on a verify chain;
//! * the executor taps the outputs of steps of non-lifted kernels (`crate::taps`, order: F15);
//!   a lifted kernel keeps the tap calls of the code it moved ([`Parts::tap`], layer = its root's).

use crate::eager::lightops::LightOps;
use crate::eager::vals::Dyn;
use crate::seams::ExpertBank;
use burn::tensor::{Device, Tensor};
use konyok_core::{Error, Result};
use konyok_graph::{
    ActivationTap, AdapterSegment, Linear, LinearFactory, MemoKey, RowsLayer, SequenceCache,
    SlotState, TransformMemo,
};
use konyok_ir::Pat;
use konyok_ir::kernel::{Backend, KernelDecl, LoadCx, Numerics, RunCx};
use konyok_ir::ty::{Attrs, Graph, Node, NodeId, SeqRows, ValId};
use konyok_ir::{MNode, Match};
use konyok_loader::source::WeightSource;
use konyok_loader::transform::InputTransform;
use konyok_mdf::Resolved;
use konyok_mdf::resolved::{AttrVal, Val};
use konyok_ops::KernelCtx;
use std::any::Any;
use std::collections::BTreeMap;
use std::sync::Arc;

/// The owned state of one forward call (`RunCx::x`).
pub struct Eager {
    pub ops: LightOps,
    pub kctx: KernelCtx,
    pub device: Device,
    /// Per [`ValId`]; `vals[0]` = the batch's tokens (`Dyn::Ids`). A value is `None` again once
    /// its last reader ran ([`crate::eager::liveness`]).
    pub vals: Vec<Option<Dyn>>,
    /// The batch's adapter segments (rows of the whole batch).
    pub adapters: Vec<AdapterSegment>,
    /// The rows whose logits are wanted, ascending (E04 `OutRows::idx`): what `select_rows` keeps.
    pub out_rows: Vec<usize>,
    /// The adapter segments re-based on `out_rows`.
    pub out_adapters: Vec<AdapterSegment>,
    pub memo: TransformMemo,
    /// GgmlCpu emulation: the oracle's KV-cell count (`konyok_exec::f` / K09 `ggml_n_kv`).
    pub kv_cells: usize,
    /// An activation tap with intermediates is attached.
    pub tapping: bool,
    /// Speculative verify: the recurrent state after every position (`CausalLm::forward_verify`).
    pub chain: Option<Vec<Vec<SlotState>>>,
}

impl std::fmt::Debug for Eager {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Eager")
            .field("vals", &self.vals.len())
            .field("out_rows", &self.out_rows)
            .field("kv_cells", &self.kv_cells)
            .finish()
    }
}

impl Eager {
    /// Empty values, no adapters, no chain.
    pub fn new(ops: LightOps, kctx: KernelCtx, device: Device, n_vals: usize) -> Eager {
        Eager {
            ops,
            kctx,
            device,
            vals: vec![None; n_vals],
            adapters: Vec::new(),
            out_rows: Vec::new(),
            out_adapters: Vec::new(),
            memo: TransformMemo::new(),
            kv_cells: 0,
            tapping: false,
            chain: None,
        }
    }
}

/// The plugin's per-forward state (`layers.rs::Pass`), so lifted code moves unchanged.
pub struct Pass<'a, 'c> {
    pub ops: LightOps,
    pub kctx: KernelCtx,
    pub seqs: &'a [SeqRows],
    pub caches: &'a mut [&'c mut dyn SequenceCache],
    /// The segments for this activation's rows ([`Parts::adapters_for`] picks them).
    pub adapters: &'a [AdapterSegment],
    pub memo: &'a mut TransformMemo,
    pub kv_cells: usize,
    pub tapping: bool,
    pub chain: Option<&'a mut Vec<Vec<SlotState>>>,
}

/// A recurrent state: `(window, cells)`, the shapes its kernel gives them (a state without cells
/// has a `cells` tensor of 0 elements).
pub type Recurrent = (Tensor<2>, Tensor<3>);

impl<'c> Pass<'_, 'c> {
    /// The cache of sequence `index` of the call (in a verify chain: the one cache of all).
    pub fn cache(&mut self, index: usize) -> Result<&mut (dyn SequenceCache + 'c)> {
        let slot = self.seqs.get(index).map(|seq| seq.slot);
        slot.and_then(|slot| self.caches.get_mut(slot))
            .map(|cache| &mut **cache)
            .ok_or_else(|| Error::Internal(format!("no cache for sequence {index}")))
    }

    /// The rows slot `slot` ([`cache_slot`]) of sequence `index`.
    pub fn rows(&mut self, index: usize, slot: usize) -> Result<&mut dyn RowsLayer> {
        self.cache(index)?.rows(slot)
    }

    /// The recurrent state `slot` of sequence `index` holds; `None` for a fresh sequence (zeros).
    /// In a verify chain the window is the one a kernel of this pass already stored for position
    /// `index`: the live one has moved on to the last position by then.
    pub fn recurrent(&mut self, index: usize, slot: usize) -> Result<Option<Recurrent>> {
        let held = self.cache(index)?.state(slot)?.get()?;
        let recorded = self
            .chain
            .as_deref()
            .and_then(|chain| chain.get(index))
            .and_then(|states| states.iter().find(|state| state.0 == slot));
        Ok(match (held, recorded) {
            (Some((_, cells)), Some((_, window, _))) => Some((window.clone(), cells)),
            (held, _) => held,
        })
    }

    /// Store the recurrent state `slot` of sequence `index` after its rows. The one place that
    /// records it on a verify chain, so a rewind finds every state: one entry per slot and
    /// position, the last one stored.
    pub fn set_recurrent(
        &mut self,
        index: usize,
        slot: usize,
        (window, cells): Recurrent,
    ) -> Result<()> {
        if let Some(chain) = self.chain.as_deref_mut() {
            let states = chain
                .get_mut(index)
                .ok_or_else(|| Error::Internal(format!("verify chain has no position {index}")))?;
            states.retain(|state| state.0 != slot);
            states.push((slot, window.clone(), cells.clone()));
        }
        let device = window.device();
        let layer = self.cache(index)?.state(slot)?;
        konyok_ops::profile::time(konyok_ops::profile::Op::KvAppend, &device, || {
            layer.set(window, cells)
        })
    }
}

impl std::fmt::Debug for Pass<'_, '_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Pass")
            .field("seqs", &self.seqs)
            .field("kv_cells", &self.kv_cells)
            .finish()
    }
}

/// What a kernel's `run` works with: the graph, the plugin-style [`Pass`], the values.
pub struct Parts<'a, 'c> {
    pub g: &'a Graph,
    pub pass: Pass<'a, 'c>,
    pub vals: &'a mut Vec<Option<Dyn>>,
    pub out_adapters: &'a [AdapterSegment],
    pub out_rows: &'a [usize],
    pub tap: Option<&'a mut dyn ActivationTap>,
}

impl std::fmt::Debug for Parts<'_, '_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Parts").field("pass", &self.pass).finish()
    }
}

/// Split a run context into [`Parts`] (`x` must be an [`Eager`]).
pub fn parts<'x, 'c>(cx: &'x mut RunCx<'_, 'c>) -> Result<Parts<'x, 'c>> {
    let e =
        cx.x.downcast_mut::<Eager>()
            .ok_or_else(|| Error::Internal("eager kernel outside the eager executor".into()))?;
    let pass = Pass {
        ops: e.ops,
        kctx: e.kctx,
        seqs: cx.seqs,
        caches: &mut *cx.caches,
        adapters: &e.adapters,
        memo: &mut e.memo,
        kv_cells: e.kv_cells,
        tapping: e.tapping,
        chain: e.chain.as_mut(),
    };
    Ok(Parts {
        g: cx.g,
        pass,
        vals: &mut e.vals,
        out_adapters: &e.out_adapters,
        out_rows: &e.out_rows,
        tap: cx.tap.as_deref_mut().map(|t| t as &mut dyn ActivationTap),
    })
}

impl Parts<'_, '_> {
    pub fn get(&self, v: ValId) -> Result<&Dyn> {
        self.vals
            .get(v as usize)
            .and_then(Option::as_ref)
            .ok_or_else(|| Error::Internal(format!("value %{v} read before it was written")))
    }

    /// Input `j` of node `n`.
    pub fn input(&self, n: &Node, j: usize) -> Result<&Dyn> {
        let v = n
            .ins
            .get(j)
            .ok_or_else(|| Error::Internal(format!("node {:?} has no input {j}", n.name)))?;
        self.get(*v)
    }

    pub fn put(&mut self, v: ValId, d: Dyn) -> Result<()> {
        let slot = self
            .vals
            .get_mut(v as usize)
            .ok_or_else(|| Error::Internal(format!("value %{v} out of range")))?;
        *slot = Some(d);
        Ok(())
    }

    /// Output `j` of node `n`.
    pub fn output(&mut self, n: &Node, j: usize, d: Dyn) -> Result<()> {
        let v = *n
            .outs
            .get(j)
            .ok_or_else(|| Error::Internal(format!("node {:?} has no output {j}", n.name)))?;
        self.put(v, d)
    }

    /// Tap `t` as `name` of `layer` when a tap is attached.
    pub fn tap(&mut self, name: &str, layer: Option<u32>, t: &Tensor<2>) -> Result<()> {
        match self.tap.as_deref_mut() {
            Some(tp) => tp.tap(name, layer.map(|l| l as usize), t),
            None => Ok(()),
        }
    }

    /// The adapter segments of an activation with `rows` rows: the batch's, or the output rows'
    /// after `select_rows` (a selection of as many rows as the batch is the identity).
    pub fn adapters_for(&self, rows: usize) -> &[AdapterSegment] {
        let all = self
            .vals
            .first()
            .and_then(Option::as_ref)
            .map_or(0, Dyn::rows);
        if rows == all {
            self.pass.adapters
        } else {
            self.out_adapters
        }
    }
}

/// The owned load-time state (`LoadCx::x`).
pub struct Loader {
    pub source: Arc<dyn WeightSource>,
    pub r: Arc<Resolved>,
    pub factory: LinearFactory,
    pub transforms: BTreeMap<String, InputTransform>,
    /// `LoadOptions::kernel_force` (`attention`, `gdn`, `short_conv`; `qmatmul` is the factory's).
    pub kernel_force: BTreeMap<String, String>,
    pub device: Device,
    pub kctx: KernelCtx,
    pub ops: LightOps,
    /// Bytes of the weights loaded so far.
    pub bytes: u64,
    /// Loaded linears by index into `r.weights` (one per weight however many kernels use it).
    pub linears: BTreeMap<u32, Arc<Linear>>,
    pub banks: BTreeMap<u32, Arc<ExpertBank>>,
    /// Dense weights (norms, conv, gates) by index into `r.weights`.
    pub dense: BTreeMap<u32, Tensor<1>>,
}

impl std::fmt::Debug for Loader {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Loader")
            .field("model", &self.r.id)
            .field("bytes", &self.bytes)
            .field("linears", &self.linears.len())
            .finish()
    }
}

/// The [`Loader`] of a load context.
pub fn loader<'x>(ld: &'x mut LoadCx<'_>) -> Result<&'x mut Loader> {
    ld.x.downcast_mut::<Loader>()
        .ok_or_else(|| Error::Internal("eager kernel prepared outside the eager loader".into()))
}

const IN: &[Pat] = &[
    Pat::Any("in0"),
    Pat::Any("in1"),
    Pat::Any("in2"),
    Pat::Any("in3"),
];

/// The pattern of a single-brick kernel: brick `b` with `n` (≤ 4) inputs, bound as `b`.
pub const fn single(b: &'static str, n: usize) -> Pat {
    Pat::Op {
        brick: b,
        args: IN.split_at(n).0,
        bind: b,
        export: false,
    }
}

/// An eager kernel's declaration (`Backend::Burn`, exact, any format).
pub const fn decl(pat: &'static Pat, rank: i32, lifted: bool) -> KernelDecl {
    KernelDecl {
        pat,
        backend: Backend::Burn,
        formats: &[],
        numerics: Numerics::Exact,
        rank,
        lifted,
    }
}

/// The [`Eager`] of a run context (prefer [`parts`]).
pub fn eager(x: &mut dyn Any) -> Result<&mut Eager> {
    x.downcast_mut::<Eager>()
        .ok_or_else(|| Error::Internal("eager kernel outside the eager executor".into()))
}

pub fn node(g: &Graph, id: NodeId) -> Result<&Node> {
    g.nodes
        .get(id as usize)
        .ok_or_else(|| Error::Internal(format!("node n{id} out of range")))
}

/// The node bound as `bind` in `m`.
pub fn bound(m: &Match, bind: &str) -> Result<NodeId> {
    m.nodes
        .iter()
        .find(|n: &&MNode| n.bind == bind)
        .map(|n| n.id)
        .ok_or_else(|| Error::Internal(format!("match at n{} binds no {bind:?}", m.root)))
}

/// The index into `Resolved::weights` of weight slot `slot` of `n` (`None`: optional, absent).
pub fn weight(n: &Node, slot: &str) -> Result<Option<u32>> {
    let i = n
        .sig
        .weights
        .iter()
        .position(|w| w.slot == slot)
        .ok_or_else(|| Error::Internal(format!("node {:?} has no weight slot {slot:?}", n.name)))?;
    Ok(n.w.get(i).copied().flatten())
}

/// [`MemoKey::input`] of a [`memo_key`]: its slot is a [`ValId`]. Entries under any other name
/// belong to the step that made them.
pub const VALUE_INPUT: &str = "val";

/// The transform-memo key of an input value.
pub fn memo_key(v: ValId) -> MemoKey {
    MemoKey::new(v as usize, VALUE_INPUT)
}

/// The cache slot of `n`'s state, from the graph's one table (`Graph::state_slots`).
pub fn cache_slot(g: &Graph, n: &Node) -> Result<usize> {
    let index = n
        .state
        .map(|state| state as usize)
        .filter(|&state| state < g.states.len())
        .ok_or_else(|| Error::Internal(format!("node {:?} has no linked state", n.name)))?;
    let slot = g
        .state_slots
        .get(index)
        .ok_or_else(|| Error::Internal(format!("state {:?} has no slot", g.states[index].id)))?;
    slot.map(|slot| slot as usize).ok_or_else(|| {
        Error::Unsupported(format!("state {:?} outside the layers", g.states[index].id))
    })
}

fn attr<'a>(a: &'a Attrs, k: &str) -> Result<&'a AttrVal> {
    a.get(k)
        .ok_or_else(|| Error::Format(format!("missing attr {k:?}")))
}

/// An integer attr.
pub fn int(a: &Attrs, k: &str) -> Result<i64> {
    match attr(a, k)? {
        AttrVal::Val(Val::Int(v)) => Ok(*v),
        o => Err(Error::Format(format!(
            "attr {k:?}: {o:?} is not an integer"
        ))),
    }
}

/// A number attr (int or float).
pub fn float(a: &Attrs, k: &str) -> Result<f64> {
    match attr(a, k)? {
        AttrVal::Val(v) => v
            .as_f64()
            .ok_or_else(|| Error::Format(format!("attr {k:?}: {v:?} is not a number"))),
        o => Err(Error::Format(format!("attr {k:?}: {o:?} is not a number"))),
    }
}

/// A word attr (`silu`, `causal`, `multi`).
pub fn text<'a>(a: &'a Attrs, k: &str) -> Result<&'a str> {
    match attr(a, k)? {
        AttrVal::Lit(s) | AttrVal::Val(Val::Str(s)) => Ok(s),
        o => Err(Error::Format(format!("attr {k:?}: {o:?} is not a word"))),
    }
}
