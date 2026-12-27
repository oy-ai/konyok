// SPDX-License-Identifier: Apache-2.0

//! The row axis of the kernels (`docs/rfc/kernel-axes.md` §3): which weight a cube reads and which
//! row of the output it writes.

use cubecl::prelude::*;
use konyok_backend::cubecl;

/// Where a cube of a GEMV works. The template sets the three outputs to the dense layout (row tile
/// `y * count_x + x` of the grid, the weight at byte 0, output row `token`); a source changes them.
#[cube]
pub trait Rows: Sized + 'static + Send + Sync {
    /// The row tile, the byte the weight starts at, and the output row of the cube.
    #[allow(clippy::too_many_arguments)]
    fn place(
        ids: &Tensor<i32>,
        slots: u32,
        rows: usize,
        row_bytes: usize,
        token: usize,
        tile: &mut usize,
        start: &mut usize,
        output: &mut usize,
    );
}

/// One weight for every token: output `[tokens, rows]`.
#[derive(Debug, Clone, Copy)]
pub struct Dense;

/// The routed experts of a MoE layer: the weight is a bank of experts back to back, the cube grid is
/// (row tile, slot, token) and slot `s` of token `t` reads expert `ids[t * slots + s]`: output
/// `[tokens, slots, rows]`.
#[derive(Debug, Clone, Copy)]
pub struct Expert;

#[cube]
impl Rows for Dense {
    fn place(
        _ids: &Tensor<i32>,
        _slots: u32,
        _rows: usize,
        _row_bytes: usize,
        _token: usize,
        _tile: &mut usize,
        _start: &mut usize,
        _output: &mut usize,
    ) {
    }
}

#[cube]
impl Rows for Expert {
    fn place(
        ids: &Tensor<i32>,
        slots: u32,
        rows: usize,
        row_bytes: usize,
        token: usize,
        tile: &mut usize,
        start: &mut usize,
        output: &mut usize,
    ) {
        *tile = CUBE_POS_X as usize;
        let slots = slots as usize;
        let slot = token * slots + CUBE_POS_Y as usize;
        *start = usize::cast_from(ids[slot]) * rows * row_bytes;
        *output = slot;
    }
}
