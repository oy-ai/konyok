// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Andrei Iashchak and oy-ai contributors

//! `k_hc_post`: `hc_post` with `kind: lowrank` (x `a[T, L, E]`, y `a[T, E]`, mix `a[T, L*E + L]`)
//! through the portable launcher `ops.hc_post_lowrank`; `Brick::eval` off CubeCL
//! ([`crate::eager::launch`]). The other forms of the brick are refused.
//!

use crate::eager::launch::{self, DevBuf};
use crate::eager::prelude::*;
use burn::tensor::DType;

/// Args `[tokens, streams, width]`, bufs `[x, y, mix, out]`.
const LAUNCHER: &str = "ops.hc_post_lowrank";

eager_kernels! {
    STREAM_UPDATE = "k_hc_post", single("hc_post", 3), 0, false, None;
}

fn guard(_kernel: &K, found: &Match, select: &SelectCx<'_>) -> bool {
    launch::is_form(select.g, found, "lowrank", &["kind"])
}

fn prepare(_kernel: &K, found: &Match, load: &mut LoadCx<'_>) -> Result<Prep> {
    let sizes: [usize; 2] = launch::row_dims(load.g, node(load.g, found.root)?, 0)?;
    let [streams, width] = sizes;
    let sample = launch::words([1, streams, width])?;
    launch::prepare(found, load, &[(LAUNCHER, &sample)], |_, _| Ok(sizes))
}

fn run(_kernel: &K, found: &Match, prep: &Prep, context: &mut RunCx<'_, '_>) -> Result<Ran> {
    launch::run::<[usize; 2]>(found, prep, context, |site, sizes, parts, root| {
        let &[streams, width] = sizes;
        let residual = parts.input(root, 0)?.a3(streams)?;
        let shape = [residual.dims()[0], streams, width];
        let inputs = vec![
            DevBuf::of(residual)?,
            DevBuf::of(parts.input(root, 1)?.a2()?)?,
            DevBuf::of(parts.input(root, 2)?.a2()?)?,
        ];
        let out = site.empty(shape, DType::F32);
        let [out] = site.launch(LAUNCHER, &launch::words(shape)?, inputs, [out])?;
        parts.output(root, 0, Dyn::A3(out.into_tensor()?))
    })
}
