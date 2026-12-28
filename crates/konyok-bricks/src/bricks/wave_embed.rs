// SPDX-License-Identifier: Apache-2.0

//! Brick `wave_embed`: `a[T, W]` to `a[T, dim]`; every output row is the same wave row, the
//! input gives only the number of rows `T`. No weights, no state.

use crate::attr::{bad, f32s, int, kinds, need, num, only, ty};
use crate::attr::prelude::*;
use crate::pure::pure_brick;

#[derive(Debug)]
pub struct WaveEmbed;

/// The wave row of `dim` values: with `half = dim / 2` and `col = 0 .. half - 1`,
/// `angle = scale * at * exp(-ln(scale) * col / half)`, then `cos(angle)` for the first half and
/// `sin(angle)` for the second; computed in f64, stored in f32. Refuses unknown attrs, a missing
/// `at`, an odd `dim` and a `scale` below 1.
pub fn wave_row(a: &Attrs) -> Result<Vec<f32>> {
    only(a, &["at", "dim", "scale"])?;
    let at = need(num(a, "at")?, "at")?;
    let dim = need(int(a, "dim", 2, 65536)?, "dim")?;
    let scale = num(a, "scale")?.unwrap_or(100.0);
    if dim % 2 != 0 {
        return Err(bad("wave_embed: attr `dim` must be even"));
    }
    if scale < 1.0 {
        return Err(bad("wave_embed: attr `scale` must be at least 1"));
    }
    let half = dim / 2;
    let ln_scale = scale.ln();
    let angles: Vec<f64> = (0..half)
        .map(|col| scale * at * (-ln_scale * col as f64 / half as f64).exp())
        .collect();
    let mut row: Vec<f32> = angles.iter().map(|angle| angle.cos() as f32).collect();
    row.extend(angles.iter().map(|angle| angle.sin() as f32));
    Ok(row)
}

/// `a[T, W]` in, `a[T, dim]` out.
fn out(a: &Attrs, ins: &[VTy]) -> Result<VTy> {
    wave_row(a)?;
    kinds("wave_embed", ins, &[VKind::Act])?;
    let dim = need(int(a, "dim", 2, 65536)?, "dim")?;
    Ok(ty(VKind::Act, &[dim as u32]))
}

/// The wave row repeated for each row of the only input.
fn run(a: &Attrs, ins: &[HostVal]) -> Result<HostVal> {
    let row = wave_row(a)?;
    let [input] = ins else {
        return Err(bad("wave_embed: want one input"));
    };
    let (shape, _) = f32s(input)?;
    let rows = shape.first().copied().unwrap_or_default();
    Ok(HostVal::F32 {
        shape: vec![rows, row.len()],
        data: row.repeat(rows),
    })
}

pure_brick!(WaveEmbed, "wave_embed", out, run);