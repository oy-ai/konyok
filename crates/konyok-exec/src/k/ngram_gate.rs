// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Andrei Iashchak and oy-ai contributors

//! `k_ngram_gate`: `ngram_gate` with `kind: conv` (x `a[T, L, E]`, e `a[T, (L + 1)*E]`, weights
//! `nk`, `nq`, `nc`, `conv`) through the portable launchers `ops.ngram_gate` and `ops.ngram_conv`,
//! once per sequence; `Brick::eval` off CubeCL ([`crate::eager::launch`]). The conv history is the
//! window of the node's recurrent state, `[(taps - 1)*dil, L*E]`, oldest row first; the sequence
//! cache owns it. A conv of one tap has no history and is refused, as is `kind: engram`.
//!

use crate::eager::cx::cache_slot;
use crate::eager::launch::{self, DevBuf};
use crate::eager::prelude::*;
use burn::tensor::DType;
use konyok_ir::ty::{Graph, Node};

/// Args `[rows, streams, width, eps]`, bufs `[x, e, nk, nq, nc, gated, normed]`.
const GATE: &str = "ops.ngram_gate";

/// Args `[rows, channels, taps, dilation]`, bufs `[x, normed, conv, history, y]`; `y` holds the
/// gated rows on entry, `history` moves on.
const CONV: &str = "ops.ngram_conv";

/// The brick's `eps` when the node names none.
const DEFAULT_EPS: f32 = 1e-6;

eager_kernels! {
    NGRAM_GATE = "k_ngram_gate", single("ngram_gate", 2), 0, false, None;
}

/// The sizes of the node.
#[derive(Clone, Copy)]
struct Sizes {
    streams: usize,
    width: usize,
    taps: usize,
    dilation: usize,
    eps: f32,
}

impl Sizes {
    fn of(graph: &Graph, root: &Node) -> Result<Sizes> {
        let [streams, width] = launch::row_dims(graph, root, 0)?;
        let optional = |name| root.attrs.get(name).is_some();
        Ok(Sizes {
            streams,
            width,
            taps: int(&root.attrs, "taps")? as usize,
            dilation: match optional("dil") {
                true => int(&root.attrs, "dil")? as usize,
                false => 1,
            },
            eps: match optional("eps") {
                true => float(&root.attrs, "eps")? as f32,
                false => DEFAULT_EPS,
            },
        })
    }

    fn channels(self) -> usize {
        self.streams * self.width
    }

    /// The rows of the conv history.
    fn depth(self) -> usize {
        self.taps.saturating_sub(1) * self.dilation
    }

    fn gate_args(self, rows: usize) -> Result<[u32; 4]> {
        let [rows, streams, width] = launch::words([rows, self.streams, self.width])?;
        Ok([rows, streams, width, self.eps.to_bits()])
    }

    fn conv_args(self, rows: usize) -> Result<[u32; 4]> {
        launch::words([rows, self.channels(), self.taps, self.dilation])
    }
}

/// The sizes and the four weights.
struct Gate {
    sizes: Sizes,
    norm_key: Tensor<1>,
    norm_query: Tensor<1>,
    norm_conv: Tensor<1>,
    conv: Tensor<1>,
}

fn guard(_kernel: &K, found: &Match, select: &SelectCx<'_>) -> bool {
    launch::is_form(select.g, found, "conv", &["kind", "eps", "taps", "dil"])
        && node(select.g, found.root)
            .and_then(|root| Sizes::of(select.g, root))
            .is_ok_and(|sizes| sizes.depth() > 0)
}

fn prepare(_kernel: &K, found: &Match, load: &mut LoadCx<'_>) -> Result<Prep> {
    let sizes = Sizes::of(load.g, node(load.g, found.root)?)?;
    let (gate, conv) = (sizes.gate_args(1)?, sizes.conv_args(1)?);
    launch::prepare(
        found,
        load,
        &[(GATE, &gate), (CONV, &conv)],
        |root, loader| {
            let mut vector = |name: &str, count: usize| {
                let index = weight(root, name)?
                    .ok_or_else(|| Error::Format(format!("{}: no weight `{name}`", root.name)))?;
                loader.vec1(index, count)
            };
            let channels = sizes.channels();
            Ok(Gate {
                sizes,
                norm_key: vector("nk", channels)?,
                norm_query: vector("nq", channels)?,
                norm_conv: vector("nc", channels)?,
                conv: vector("conv", channels * sizes.taps)?,
            })
        },
    )
}

fn run(_kernel: &K, found: &Match, prep: &Prep, context: &mut RunCx<'_, '_>) -> Result<Ran> {
    launch::run::<Gate>(found, prep, context, |site, data, parts, root| {
        let sizes = data.sizes;
        let channels = sizes.channels();
        let slot = cache_slot(parts.g, root)?;
        let residual = parts.input(root, 0)?.a2()?;
        let embed = parts.input(root, 1)?.a2()?;
        let device = residual.device();
        let mut outs = Vec::with_capacity(parts.pass.seqs.len());
        for (index, seq) in parts.pass.seqs.iter().enumerate() {
            let rows = seq.rows.len();
            let own = |tensor: &Tensor<2>| {
                let columns = tensor.dims()[1];
                DevBuf::of(tensor.clone().slice([seq.rows.clone(), 0..columns]))
            };
            let current = own(&residual)?;
            let inputs = vec![
                current.clone(),
                own(&embed)?,
                DevBuf::of(data.norm_key.clone())?,
                DevBuf::of(data.norm_query.clone())?,
                DevBuf::of(data.norm_conv.clone())?,
            ];
            let fresh = || site.empty([rows, channels], DType::F32);
            let [gated, normed] =
                site.launch(GATE, &sizes.gate_args(rows)?, inputs, [fresh(), fresh()])?;
            let shape = [sizes.depth(), channels];
            let (history, cells) = launch::recurrent(parts, root, index, shape, &device)?;
            let inputs = vec![current, normed, DevBuf::of(data.conv.clone())?];
            let updated = [DevBuf::of(history)?, gated];
            let [history, out] = site.launch(CONV, &sizes.conv_args(rows)?, inputs, updated)?;
            let state = (history.into_tensor()?, cells);
            parts.pass.set_recurrent(index, slot, state)?;
            outs.push(out.into_tensor::<2, _>()?);
        }
        let shape = [residual.dims()[0], sizes.streams, sizes.width];
        parts.output(root, 0, Dyn::A3(Tensor::cat(outs, 0).reshape(shape)))
    })
}
