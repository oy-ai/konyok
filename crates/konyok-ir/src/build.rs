// SPDX-License-Identifier: Apache-2.0

//! Tasks I01–I03 (H): a resolved MDF → a typed [`Graph`]. Order: [`types`], [`weights`],
//! [`states`]. All errors are `Error::Format` unless stated.

use crate::brick::BrickRegistry;
use crate::ty::{Attrs, Dim, Graph, Node, NodeId, StateKind, VKind, VTy, Value};
use konyok_core::{DType, Error, Result};
use konyok_graph::cache::{CacheLayout, LayerCacheKind, RowsPlace};
use konyok_mdf::resolved::{StateDecl, StateTy, TensorIndex, TensorInfo, VarEnv};
use konyok_mdf::schema::{Family, Round, RowsElem};
use konyok_mdf::{Resolved, adapter};

/// I01. One [`crate::ty::Node`] per `r.nodes[i]` (same index): look the op up in
/// [`crate::BrickRegistry`] (unknown → `Error::Unsupported` naming op and node id), run
/// `Brick::infer` on the types of `in_vals` (an infer error is wrapped with the node id), and
/// require `sig.outs.len() == out_vals.len()`. `vals[0]` = the input (`Family::input`), `src:
/// None`: `tokens` of type `ids[T]`, or in a vision graph `image` of type `pix[T,T,3]` (an image
/// `[H,W,3]`); every out value gets its type from `sig.outs` and `src` = the node. `w` = `None`
/// per slot, `state_id` = `FlatNode::state`, `state` = `None`; `states` = `r.states`; `logits` =
/// the last out written under the family's output name (`Family::output`: `logits`, `rows`).
/// The other reserved inputs (`Resolved::inputs`: `media`, `media_pos`; NV2 / S5) are typed at
/// their first reader, `src: None`: `media_pos` = `pos[T,4]`; `media` = `a[T,E]`, E the last dim
/// of the reader's first other activation input (inject's `x`: the encoder rows are as wide as
/// the stream they replace).
pub fn types(r: &Resolved) -> Result<Graph> {
    let extra = r.inputs().split_off(1);
    let ty = match r.family {
        Family::Vision => VTy::new(VKind::Pix, &[Dim::T, Dim::T, Dim::C(3)]),
        _ => VTy::new(VKind::Ids, &[Dim::T]),
    };
    let tokens = Value { ty, src: None };
    let output = r.family.output();
    let mut vals: Vec<Option<Value>> = vec![Some(tokens)];
    let mut nodes = Vec::with_capacity(r.nodes.len());
    let mut logits = None;
    for (i, n) in r.nodes.iter().enumerate() {
        let b = BrickRegistry::get(&n.op).ok_or_else(|| {
            Error::Unsupported(format!("node {}: no brick for op {}", n.id, n.op))
        })?;
        for (k, &v) in n.in_vals.iter().enumerate() {
            let Some(&(name, _)) = extra.iter().find(|x| x.1 == v) else {
                continue;
            };
            if let Some(Some(_)) = vals.get(v as usize) {
                continue;
            }
            let ty = if name == "media_pos" {
                VTy::new(VKind::Pos, &[Dim::T, Dim::C(4)])
            } else {
                let width = n
                    .in_vals
                    .iter()
                    .enumerate()
                    .filter(|&(j, _)| j != k)
                    .find_map(|(_, &u)| match vals.get(u as usize) {
                        Some(Some(x)) if x.ty.kind == VKind::Act => x.ty.dims.last().copied(),
                        _ => None,
                    })
                    .ok_or_else(|| {
                        Error::Format(format!(
                            "node {}: `{name}` takes its width from an activation input beside it",
                            n.id
                        ))
                    })?;
                VTy::new(VKind::Act, &[Dim::T, width])
            };
            if vals.len() <= v as usize {
                vals.resize(v as usize + 1, None);
            }
            vals[v as usize] = Some(Value { ty, src: None });
        }
        let ins = n
            .in_vals
            .iter()
            .map(|&v| match vals.get(v as usize) {
                Some(Some(x)) => Ok(x.ty.clone()),
                _ => Err(Error::Format(format!(
                    "node {}: value {v} is read before it is written",
                    n.id
                ))),
            })
            .collect::<Result<Vec<_>>>()?;
        let attrs = Attrs(n.attrs.clone());
        let sig = b
            .infer(&attrs, &ins)
            .map_err(|e| Error::Format(format!("node {}: {e}", n.id)))?;
        if sig.outs.len() != n.out_vals.len() {
            return Err(Error::Format(format!(
                "node {}: brick gives {} outputs, node writes {}",
                n.id,
                sig.outs.len(),
                n.out_vals.len()
            )));
        }
        for (&v, ty) in n.out_vals.iter().zip(&sig.outs) {
            let v = v as usize;
            if vals.len() <= v {
                vals.resize(v + 1, None);
            }
            vals[v] = Some(Value {
                ty: ty.clone(),
                src: Some(i as NodeId),
            });
        }
        for (name, &v) in n.outs.iter().zip(&n.out_vals) {
            if name == output {
                logits = Some(v);
            }
        }
        nodes.push(Node {
            op: b.id(),
            name: n.id.clone(),
            layer: n.layer,
            ins: n.in_vals.clone(),
            outs: n.out_vals.clone(),
            attrs,
            w: vec![None; sig.weights.len()],
            sig,
            state_id: n.state.clone(),
            state: None,
        });
    }
    let vals = vals
        .into_iter()
        .enumerate()
        .map(|(v, x)| x.ok_or_else(|| Error::Format(format!("value {v} is never written"))))
        .collect::<Result<Vec<_>>>()?;
    Ok(Graph {
        nodes,
        vals,
        states: r.states.clone(),
        state_slots: Vec::new(),
        logits,
        taps: r.taps.clone(),
    })
}

/// Shapes equal up to LEADING 1 dims (row-major `[n]` ≡ `[1, n]` ≡ `[1, 1, n]`: the same bytes,
/// GGUF `ne [n]` ≡ `[n, 1]`). Trailing 1s are not equal: `[n, 1]` is n rows of one value, whose
/// innermost (block) axis is 1, another layout for a quantized tensor.
fn lead1_eq(a: &[u64], b: &[u64]) -> bool {
    let strip = |s: &[u64]| s.iter().position(|&d| d != 1).unwrap_or(s.len());
    a[strip(a)..] == b[strip(b)..]
}

/// I02. Bind `r.weights` to slots: weight `b` goes to the slot of `g.nodes[b.node]` named
/// `b.slot`; with a file, the shape after `b.via` (`konyok_mdf::adapter::chain` over a `VarEnv` of
/// `r.hparams` whose tensors are the files of `r.weights`) must equal the slot shape up to leading
/// 1 dims (`[n]` binds `[1, n]`; N07 re-spec), and the
/// slot's `w` = `Some(index of b)`. Mismatches: unknown slot, shape differs (both shapes
/// printed), required slot with no file. All of them are listed in one error, `; `-separated,
/// each naming `b.site` (or node name and slot when unbound).
pub fn weights(g: &mut Graph, r: &Resolved) -> Result<()> {
    weights_in(g, r, &TensorIndex::default())
}

/// I02 with the source's tensor index `ti`: the `VarEnv`'s tensors are `ti` plus the files of
/// `r.weights`, so the parts a `concat` or `scale` adapter names (no slot binds them) are typed.
pub fn weights_in(g: &mut Graph, r: &Resolved, ti: &TensorIndex) -> Result<()> {
    let mut tensors = ti.clone();
    tensors.0.extend(r.weights.iter().filter_map(|b| {
        let (file, ty) = (b.file.as_ref()?, b.ty.as_ref()?);
        Some((
            file.clone(),
            TensorInfo {
                ty: ty.clone(),
                bytes: 0,
            },
        ))
    }));
    let env = VarEnv {
        vars: r
            .hparams
            .0
            .iter()
            .map(|(k, v)| (k.clone(), v.clone()))
            .collect(),
        tensors,
    };
    let mut errs = Vec::new();
    let mut seen: Vec<Vec<bool>> = g
        .nodes
        .iter()
        .map(|n| vec![false; n.sig.weights.len()])
        .collect();
    for (bi, b) in r.weights.iter().enumerate() {
        let Some(n) = g.nodes.get(b.node) else {
            errs.push(format!("{}: node {} out of range", b.site, b.node));
            continue;
        };
        let Some(si) = n.sig.weights.iter().position(|s| s.slot == b.slot) else {
            errs.push(format!("{}: unknown slot {}", b.site, b.slot));
            continue;
        };
        seen[b.node][si] = true;
        let want = n.sig.weights[si].clone();
        match (&b.file, &b.ty) {
            (Some(_), Some(ty)) => match adapter::chain(ty, &b.via, &env) {
                Ok(got) if lead1_eq(&got.shape, &want.shape) => {
                    g.nodes[b.node].w[si] = Some(bi as u32)
                }
                Ok(got) => errs.push(format!(
                    "{}: shape {:?} != slot {} {:?}",
                    b.site, got.shape, want.slot, want.shape
                )),
                Err(e) => errs.push(format!("{}: {e}", b.site)),
            },
            _ if !want.optional => {
                errs.push(format!(
                    "{}: no file for required slot {}",
                    b.site, want.slot
                ));
            }
            _ => {}
        }
    }
    for (ni, n) in g.nodes.iter().enumerate() {
        for (si, s) in n.sig.weights.iter().enumerate() {
            if !s.optional && !seen[ni][si] {
                errs.push(format!("{}.{}: unbound", n.name, s.slot));
            }
        }
    }
    if errs.is_empty() {
        Ok(())
    } else {
        Err(Error::Format(errs.join("; ")))
    }
}

/// I03. Link state: a node whose `sig.state` is `Some(kind)` needs a `state_id` naming an entry
/// of `g.states` of that kind (`Kv`, `Recurrent`, `Rows`), and gets `state = Some(index)`; a
/// missing or unknown id, a kind mismatch, or a `state_id` on a brick without state → error.
/// Several nodes may share one state. The cache slots of the states follow
/// ([`Graph::state_slots`] = [`state_slots`]).
pub fn states(g: &mut Graph) -> Result<()> {
    g.state_slots = state_slots(&g.nodes, &g.states);
    for n in &mut g.nodes {
        match (n.sig.state, n.state_id.as_deref()) {
            (None, None) => {}
            (None, Some(id)) => {
                return Err(Error::Format(format!(
                    "node {}: state {id} on a brick without state",
                    n.name
                )));
            }
            (Some(kind), None) => {
                return Err(Error::Format(format!(
                    "node {}: {kind:?} state needs a state id",
                    n.name
                )));
            }
            (Some(kind), Some(id)) => {
                let i =
                    g.states.iter().position(|s| s.id == id).ok_or_else(|| {
                        Error::Format(format!("node {}: unknown state {id}", n.name))
                    })?;
                let ok = matches!(
                    (kind, &g.states[i].ty),
                    (StateKind::Kv, StateTy::Kv { .. })
                        | (StateKind::Recurrent, StateTy::Recurrent { .. })
                        | (StateKind::Rows(_), StateTy::Rows { .. })
                );
                if !ok {
                    return Err(Error::Format(format!(
                        "node {}: state {id} is not a {kind:?} state",
                        n.name
                    )));
                }
                n.state = Some(i as u32);
            }
        }
    }
    Ok(())
}

/// Layers of the graph: 1 + the highest `layer` of its nodes and states (0 without one).
fn layer_count(nodes: &[Node], states: &[StateDecl]) -> usize {
    let of_nodes = nodes.iter().filter_map(|node| node.layer);
    let of_states = states.iter().filter_map(|state| state.layer);
    of_nodes
        .chain(of_states)
        .max()
        .map_or(0, |layer| layer as usize + 1)
}

/// The cache slot of every state: a layer's first state (in `states` order) has the slot of its
/// layer, every further one the next slot after the last layer, in `states` order; `None` for a
/// state outside the layers. A graph with at most one state per layer thus has slot = layer.
pub fn state_slots(nodes: &[Node], states: &[StateDecl]) -> Vec<Option<u32>> {
    let layers = layer_count(nodes, states);
    let mut taken = vec![false; layers];
    let mut next = layers as u32;
    states
        .iter()
        .map(|state| {
            let layer = state.layer?;
            if !std::mem::replace(&mut taken[layer as usize], true) {
                return Some(layer);
            }
            next += 1;
            Some(next - 1)
        })
        .collect()
}

/// The place the users of state `index` keep its rows in: `None` when no node uses it, an error
/// naming both nodes when two disagree.
fn rows_place(g: &Graph, index: usize) -> Result<Option<RowsPlace>> {
    let mut first: Option<(&str, RowsPlace)> = None;
    for node in &g.nodes {
        let (Some(StateKind::Rows(used)), Some(state)) = (node.sig.state, node.state) else {
            continue;
        };
        if state as usize != index {
            continue;
        }
        match first {
            Some((name, place)) if place != used.place => {
                return Err(Error::Format(format!(
                    "state {}: node {name} keeps its rows on the {place:?} side, node {} on the {:?} side",
                    g.states[index].id, node.name, used.place
                )));
            }
            Some(_) => {}
            None => first = Some((&node.name, used.place)),
        }
    }
    Ok(first.map(|(_, place)| place))
}

/// The cache layout of a graph under the sequential schedule, one slot per state
/// ([`Graph::state_slots`]) and `None` for a layer without one. `kv` is the storage type of `Kv`
/// states without a `round`. A `Rows` state no node uses takes no storage (`None`). An error: rows
/// no cache stores ([`LayerCacheKind::check_rows`]), or users that disagree on their place.
pub fn cache_layout(g: &Graph, kv: DType) -> Result<CacheLayout> {
    let layers = layer_count(&g.nodes, &g.states);
    let extra = g.state_slots.iter().flatten();
    let slots = extra.fold(layers, |count, &slot| count.max(slot as usize + 1));
    let mut layout = CacheLayout::sequential(vec![LayerCacheKind::None; slots]);
    if g.state_slots.len() != g.states.len() {
        return Err(Error::Internal("graph: its states have no slots".into()));
    }
    for (index, (state, slot)) in g.states.iter().zip(&g.state_slots).enumerate() {
        let (Some(layer), Some(slot)) = (state.layer, slot) else {
            continue;
        };
        let kind = match (&state.ty, rows_place(g, index)?) {
            (StateTy::Rows { width, elem }, Some(place)) => LayerCacheKind::Rows {
                width: *width as usize,
                elem: match elem {
                    RowsElem::F32 => DType::F32,
                    RowsElem::F16 => DType::F16,
                    RowsElem::U32 => DType::U32,
                },
                place,
            },
            (ty, _) => fixed_kind(ty, kv),
        };
        kind.check_rows()
            .map_err(|error| Error::Unsupported(format!("state {}: {error}", state.id)))?;
        layout.layers[*slot as usize] = kind;
        layout.slot_layer[*slot as usize] = layer as usize;
    }
    Ok(layout)
}

/// Refuse a graph with a node whose written rows are not one per row of the call: the sequence
/// cache cuts rows at a position, which a row that covers several positions does not allow.
pub fn rows_per_position(g: &Graph) -> Result<()> {
    for node in &g.nodes {
        if let Some(StateKind::Rows(used)) = node.sig.state
            && let Some(positions) = used.writes.filter(|&positions| positions != 1)
        {
            return Err(Error::Unsupported(format!(
                "node {} ({}): one row of its state covers {positions} positions; the sequence \
                 cache stores one row per position",
                node.name, node.op
            )));
        }
    }
    Ok(())
}

/// The cache kind of a state that needs no place: `Kv` and `Recurrent`; `None` for `Rows`.
fn fixed_kind(ty: &StateTy, kv: DType) -> LayerCacheKind {
    match *ty {
        StateTy::Kv { heads, dim, round } => LayerCacheKind::Kv {
            n_head_kv: heads as usize,
            head_dim: dim as usize,
            dtype: match round {
                Some(Round::Q8_0) => DType::quant("q8_0").unwrap_or(kv),
                None => kv,
            },
            rotation: None,
        },
        StateTy::Recurrent { window, cells } => LayerCacheKind::Recurrent {
            conv_elems: window as usize,
            state_elems: cells as usize,
        },
        StateTy::Rows { .. } => LayerCacheKind::None,
    }
}

/// I03. Cache kind per layer `0..n`, `n` = 1 + the highest `layer` of `g.states` (0 when none):
/// a `Kv` state → `Kv { n_head_kv: heads, head_dim: dim, dtype: kv, rotation: None }`
/// (`round: q8_0` → dtype `DType::quant("q8_0")`); `Recurrent { window, cells }` →
/// `Recurrent { conv_elems: window, state_elems: cells }`; no state → `None`. A layer's first
/// state (in `g.states` order) decides; states without a layer are ignored. Only for an executor
/// that keeps its states itself (the plan executor); a sequence cache takes [`cache_layout`].
pub fn cache_kinds(g: &Graph, kv: DType) -> Vec<LayerCacheKind> {
    let n = g
        .states
        .iter()
        .filter_map(|s| s.layer)
        .max()
        .map_or(0, |l| l as usize + 1);
    let mut out = vec![LayerCacheKind::None; n];
    for state in g.states.iter().rev() {
        if let Some(layer) = state.layer {
            out[layer as usize] = fixed_kind(&state.ty, kv);
        }
    }
    out
}
