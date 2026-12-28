// SPDX-License-Identifier: Apache-2.0

//! Kernel `k_wave_embed`: the `wave_embed` brick on a device. `prepare` computes the wave row
//! with `konyok_bricks::bricks::wave_embed::wave_row` and uploads it as a `[1, dim]` tensor;
//! `run` expands that row to the rows of the node's only input.

use crate::eager::prelude::*;

eager_kernels! {
    WAVE_EMBED = "k_wave_embed", single("wave_embed", 1), 0, false, None;
}

fn guard(_k: &K, _m: &Match, _select: &SelectCx<'_>) -> bool {
    true
}

fn prepare(k: &K, m: &Match, load: &mut LoadCx<'_>) -> Result<Prep> {
    let _ = k;
    let row = konyok_bricks::bricks::wave_embed::wave_row(&node(load.g, m.root)?.attrs)?;
    let dim = row.len();
    let device = loader(load)?.device.clone();
    Ok(Prep(Box::new(Tensor::<2>::from_data(
        TensorData::new(row, [1, dim]),
        &device,
    ))))
}

fn run(k: &K, m: &Match, p: &Prep, exec: &mut RunCx<'_, '_>) -> Result<Ran> {
    let _ = k;
    let row = p
        .0
        .downcast_ref::<Tensor<2>>()
        .ok_or_else(|| Error::Internal("wave_embed: prep is not a row".into()))?;
    let mut pa = parts(exec)?;
    let n = node(pa.g, m.root)?;
    let rows = pa.input(n, 0)?.a2()?.dims()[0];
    let dim = row.dims()[1];
    pa.output(n, 0, Dyn::A2(row.clone().expand([rows, dim])))?;
    Ok(Ran::Done)
}