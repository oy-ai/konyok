// SPDX-License-Identifier: Apache-2.0

//! Task E08 (H): the host interpreter over `Brick::eval` (the reference of every kernel).

use crate::open::Files;
use konyok_core::{Error, Result, SharedBytes};
use konyok_ir::BrickRegistry;
use konyok_ir::Dim;
use konyok_ir::ty::{Graph, HostState, HostVal, HostW, SeqRows, ValId};
use konyok_loader::source::{RawTensor, WeightSource};
use konyok_loader::transform::{InputTransform, plan_all};
use konyok_mdf::Resolved;
use konyok_mdf::layout::Data;
use konyok_mdf::resolved::{StateTy, TensorTy};
use konyok_tokenizer::TokenId;
use std::borrow::Cow;

/// E08. Run `g` (built from `r` by `konyok_ir::build::{types, weights, states}`) on the host for one
/// sequence of `tokens` at position 0: values in node order through
/// `BrickRegistry::require(node.op)?.eval(..)` with weights `HostW { shape, ggml, bytes }` read
/// from `src` (`r.weights[node.w[j]]`'s file), one `HostState` per `g.states` entry (one slot),
/// `seqs = [SeqRows { rows: 0..tokens.len(), pos0: 0, slot: 0 }]`. Returns the data of
/// `g.logits` (row-major `[rows, vocab]`, the rows `select_rows` kept). A graph that reads the
/// reserved `media` / `media_pos` (an `inject`, V12-22) gets them empty (`[0, width]`, `[0, 4]`):
/// text only. No logits value, or a value read before it is written, is `Error::Format`.
pub fn eval_graph(
    g: &Graph,
    r: &Resolved,
    src: &dyn WeightSource,
    tokens: &[TokenId],
) -> Result<Vec<f32>> {
    let n = tokens.len();
    let tokens = HostVal::U32 {
        shape: vec![n],
        data: tokens.to_vec(),
    };
    let seqs = [SeqRows {
        rows: 0..n,
        pos0: 0,
        slot: 0,
        shift: 0,
    }];
    let mut inputs = vec![(r.family.input(), tokens)];
    let named = r.inputs();
    if let Some(&(_, mv)) = named.iter().find(|(n, _)| *n == "media") {
        let width = match g.vals.get(mv as usize).and_then(|v| v.ty.dims.last()) {
            Some(Dim::C(w)) => *w as usize,
            _ => return Err(Error::Format("graph: `media` has no fixed width".into())),
        };
        inputs.push((
            "media",
            HostVal::F32 {
                shape: vec![0, width],
                data: Vec::new(),
            },
        ));
    }
    if named.iter().any(|(n, _)| *n == "media_pos") {
        inputs.push((
            "media_pos",
            HostVal::U32 {
                shape: vec![0, 4],
                data: Vec::new(),
            },
        ));
    }
    let mut vals = eval_vals(g, r, src, &inputs, &seqs)?;
    let vid = g
        .logits
        .ok_or_else(|| Error::Format("graph has no logits value".into()))?;
    match vals.get_mut(vid as usize).and_then(Option::take) {
        Some(HostVal::F32 { data, .. }) => Ok(data),
        _ => Err(Error::Format(format!(
            "logits value {vid} is not written f32"
        ))),
    }
}

/// `t` applied to each row of an f32 value: `w` features (the weight's input width), else its last dim.
fn rows(v: &mut HostVal, t: &InputTransform, w: Option<u64>) -> Result<()> {
    let HostVal::F32 { shape, data } = v else {
        return Err(Error::Format(
            "hadamard transform of a non-f32 value".into(),
        ));
    };
    let w = w
        .map_or_else(|| shape.last().copied().unwrap_or(1), |w| w as usize)
        .max(1);
    data.chunks_mut(w).try_for_each(|r| t.apply_reference(r))
}

/// A value read before it is written is `Error::Format`.
fn read(vals: &[Option<HostVal>], v: ValId) -> Result<HostVal> {
    vals.get(v as usize)
        .and_then(Option::as_ref)
        .cloned()
        .ok_or_else(|| Error::Format(format!("value {v} read before it is written")))
}

/// The type and tensor of weight `i` (`r.weights[i]`): the file tensor as is, or after its `via`
/// chain (`konyok_mdf::layout::realize`: a `split` of a fused tensor) when it has one.
fn weight<'a>(
    r: &'a Resolved,
    src: &dyn WeightSource,
    i: usize,
    node: &str,
) -> Result<(Cow<'a, TensorTy>, RawTensor)> {
    let bw = r
        .weights
        .get(i)
        .ok_or_else(|| Error::Format(format!("node {node}: weight {i} out of range")))?;
    let (Some(file), Some(ty)) = (bw.file.as_deref(), bw.ty.as_ref()) else {
        return Err(Error::Format(format!(
            "node {node}: weight {} has no file",
            bw.site
        )));
    };
    let mut raw = src.tensor(&konyok_mdf::layout::key(
        src.format() == "mdf",
        &bw.src,
        file,
    ))?;
    if bw.via.is_empty() {
        return Ok((Cow::Borrowed(ty), raw));
    }
    let laid = konyok_mdf::layout::realize(bw, &Files(src))?;
    raw.bytes = match laid.data {
        Data::View { off, len } => raw.bytes.slice(off as usize..(off + len) as usize)?,
        Data::Owned(b) => SharedBytes::from_vec(b),
    };
    Ok((Cow::Owned(laid.ty), raw))
}

/// V12-10. The loop of [`eval_graph`] with named graph inputs and the caller's `seqs`: `inputs`
/// binds reserved inputs by name (`tokens` or `image`, `media`, `media_pos`; [`Resolved::inputs`]);
/// a name the graph does not read is `Error::Format`. Each state gets one slot per sequence slot
/// (`max slot + 1`): zeros for a recurrent `[window | cells]`, empty otherwise (the bricks grow it).
/// Returns every value (`None` = not written).
pub fn eval_vals(
    g: &Graph,
    r: &Resolved,
    src: &dyn WeightSource,
    inputs: &[(&str, HostVal)],
    seqs: &[SeqRows],
) -> Result<Vec<Option<HostVal>>> {
    let plan = plan_all(src)?;
    let mut vals: Vec<Option<HostVal>> = vec![None; g.vals.len()];
    let named = r.inputs();
    for (name, v) in inputs {
        let (_, id) = named
            .iter()
            .find(|(n, _)| n == name)
            .ok_or_else(|| Error::Format(format!("graph input `{name}`: not read by {}", r.id)))?;
        let slot = vals.get_mut(*id as usize).ok_or_else(|| {
            Error::Format(format!("graph input `{name}`: value {id} out of range"))
        })?;
        *slot = Some(v.clone());
    }
    let slots = seqs.iter().map(|s| s.slot + 1).max().unwrap_or(1);
    let mut states: Vec<HostState> = g
        .states
        .iter()
        .map(|d| HostState {
            per_seq: vec![
                match d.ty {
                    StateTy::Recurrent { window, cells } => vec![0.0; (window + cells) as usize],
                    _ => Vec::new(),
                };
                slots
            ],
        })
        .collect();
    for node in &g.nodes {
        let mut ins = node
            .ins
            .iter()
            .map(|&v| read(&vals, v))
            .collect::<Result<Vec<_>>>()?;
        let raws = node
            .w
            .iter()
            .map(|w| match w {
                Some(i) => weight(r, src, *i as usize, &node.name).map(Some),
                None => Ok(None),
            })
            .collect::<Result<Vec<_>>>()?;
        let ws: Vec<Option<HostW<'_>>> = raws
            .iter()
            .map(|w| {
                w.as_ref().map(|(ty, raw)| HostW {
                    shape: &ty.shape,
                    ggml: ty.ggml,
                    bytes: raw.bytes.as_ref(),
                })
            })
            .collect();
        let tr = raws
            .iter()
            .flatten()
            .find_map(|(ty, raw)| plan.get(&raw.name).map(|t| (t, ty.shape.last().copied())));
        if let (Some((t @ InputTransform::Hadamard { .. }, w)), Some(x)) = (tr, ins.first_mut()) {
            rows(x, t, w)?;
        }
        if node.op == "kv_append" {
            for x in &mut ins {
                if let HostVal::F32 { data, .. } = x {
                    konyok_quant::act::round_plain_act(konyok_core::DType::F16, data);
                }
            }
        }
        let st = match node.state {
            Some(s) => Some(states.get_mut(s as usize).ok_or_else(|| {
                Error::Format(format!("node {}: state {s} out of range", node.name))
            })?),
            None => None,
        };
        let mut outs = BrickRegistry::require(node.op)?.eval(&node.attrs, &ins, &ws, st, seqs)?;
        if let (Some((t @ InputTransform::InverseHadamardAfterLookup { .. }, _)), Some(x)) =
            (tr, outs.first_mut())
        {
            rows(x, t, None)?;
        }
        if outs.len() != node.outs.len() {
            return Err(Error::Format(format!(
                "node {}: {} outputs for {} values",
                node.name,
                outs.len(),
                node.outs.len()
            )));
        }
        for (&v, o) in node.outs.iter().zip(outs) {
            if let Some(slot) = vals.get_mut(v as usize) {
                *slot = Some(o);
            }
        }
    }
    Ok(vals)
}
