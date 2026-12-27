// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Andrei Iashchak and oy-ai contributors

//! `k_hc_collapse`: `hc_collapse` with `kind: lowrank` (x `a[T, L, E]`, mix `a[T, L*E + L]` or
//! `a[T, L*E]`, weight `norm[L*E]`) through the portable launcher `ops.hc_collapse_lowrank`;
//! `Brick::eval` off CubeCL ([`crate::eager::launch`]). The other forms of the brick are refused.
//!

use crate::eager::launch::{self, DevBuf};
use crate::eager::prelude::*;
use burn::tensor::DType;

/// Args `[tokens, streams, width, mix, eps, lane = 0]`, bufs `[x, mix, norm, out]`.
const LAUNCHER: &str = "ops.hc_collapse_lowrank";

/// The brick's `norm_eps` when the node names none.
const DEFAULT_EPS: f32 = 1e-6;

eager_kernels! {
    STREAM_COLLAPSE = "k_hc_collapse", single("hc_collapse", 2), 0, false, None;
}

/// The sizes per row, `norm_eps` and the norm weight.
struct Collapse {
    streams: usize,
    width: usize,
    mix: usize,
    eps: f32,
    norm: Tensor<1>,
}

/// The launcher's arguments for `tokens` rows.
fn args(tokens: usize, streams: usize, width: usize, mix: usize, eps: f32) -> Result<[u32; 6]> {
    let [tokens, streams, width, mix] = launch::words([tokens, streams, width, mix])?;
    Ok([tokens, streams, width, mix, eps.to_bits(), 0])
}

fn guard(_kernel: &K, found: &Match, select: &SelectCx<'_>) -> bool {
    launch::is_form(select.g, found, "lowrank", &["kind", "norm_eps"])
}

fn prepare(_kernel: &K, found: &Match, load: &mut LoadCx<'_>) -> Result<Prep> {
    let root = node(load.g, found.root)?;
    let [streams, width] = launch::row_dims(load.g, root, 0)?;
    let [mix] = launch::row_dims(load.g, root, 1)?;
    let eps = match root.attrs.get("norm_eps") {
        Some(_) => float(&root.attrs, "norm_eps")? as f32,
        None => DEFAULT_EPS,
    };
    let sample = args(1, streams, width, mix, eps)?;
    launch::prepare(found, load, &[(LAUNCHER, &sample)], |root, loader| {
        let norm = weight(root, "norm")?
            .ok_or_else(|| Error::Format(format!("{}: no weight `norm`", root.name)))?;
        Ok(Collapse {
            streams,
            width,
            mix,
            eps,
            norm: loader.vec1(norm, streams * width)?,
        })
    })
}

fn run(_kernel: &K, found: &Match, prep: &Prep, context: &mut RunCx<'_, '_>) -> Result<Ran> {
    launch::run::<Collapse>(found, prep, context, |site, data, parts, root| {
        let &Collapse {
            streams,
            width,
            mix,
            eps,
            ..
        } = data;
        let residual = parts.input(root, 0)?.a3(streams)?;
        let gates = parts.input(root, 1)?.a2()?;
        let [tokens, _, have] = residual.dims();
        if have != width || gates.dims() != [tokens, mix] {
            return Err(Error::InvalidInput(format!(
                "{}: x {:?} and mix {:?}, want [T, {streams}, {width}] and [T, {mix}]",
                root.name,
                residual.dims(),
                gates.dims()
            )));
        }
        let inputs = vec![
            DevBuf::of(residual)?,
            DevBuf::of(gates)?,
            DevBuf::of(data.norm.clone())?,
        ];
        let out = site.empty([tokens, width], DType::F32);
        let args = args(tokens, streams, width, mix, eps)?;
        let [out] = site.launch(LAUNCHER, &args, inputs, [out])?;
        parts.output(root, 0, Dyn::A2(out.into_tensor()?))
    })
}
