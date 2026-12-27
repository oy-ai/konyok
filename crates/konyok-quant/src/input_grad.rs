// SPDX-License-Identifier: Apache-2.0

//! Host input gradients for quantised matmul: `dx = dy · W` (`dy: [tokens, rows]` →
//! `[tokens, cols]`), the gradient the adapters before a frozen quantised site receive.
//!
//! One generic loop covers every block format the engine serves — Q4_K, Q5_K, Q6_K, Q8_0, Q2_0
//! and the PQ2_0 ternary codec — through the formats' own block decoders: each weight row is
//! decoded block by block by [`crate::decode_row`] and folded into the gradient, so the dense
//! weight is never materialised. Sums accumulate in f64 with a single final rounding, so the
//! result equals the dense `dy · decode(W)` up to summation order.

use crate::{QWeight, decode_row};
use burn::tensor::Tensor;
use konyok_core::{Error, Result};

/// `dx[t, c] = Σ_r dy[t, r] · W[r, c]` on the host: every row of the quantised weight `w`
/// (`[rows, cols]`) is decoded block by block and folded into an f64 accumulator, rounded to
/// f32 once at the end. `dy` holds `tokens · rows` values, row-major (`dy[t, r]` at
/// `dy[t · rows + r]`). Errors: `Error::InvalidInput` for a wrong `dy` length, `Error::Format`
/// for bad geometry or weight bytes that are too short.
pub fn input_grad(w: &QWeight, dy: &[f32], tokens: usize) -> Result<Vec<f32>> {
    if dy.len() != tokens * w.rows {
        return Err(Error::InvalidInput(format!(
            "{}: {} gradient values for {tokens} tokens × {} rows",
            w.name,
            dy.len(),
            w.rows
        )));
    }
    let (bytes, bytes_per_row) = crate::cpu::weight_rows(w)?;
    let mut sums = vec![0.0f64; tokens * w.cols];
    for (row_index, row) in bytes.chunks_exact(bytes_per_row).enumerate() {
        let decoded = decode_row(w.format, row, w.cols)?;
        for token in 0..tokens {
            let coefficient = f64::from(dy[token * w.rows + row_index]);
            for (column, value) in decoded.iter().enumerate() {
                sums[token * w.cols + column] += coefficient * f64::from(*value);
            }
        }
    }
    Ok(sums.into_iter().map(|sum| sum as f32).collect())
}

/// [`input_grad`] as the kernel entry point: reads `dy` (`[tokens, rows]`) off the device,
/// computes `dx = dy · W` on the host and returns `[tokens, w.cols]` on `dy`'s device.
pub fn matmul_input_grad(w: &QWeight, dy: Tensor<2>) -> Result<Tensor<2>> {
    let [tokens, rows] = dy.dims();
    if rows != w.rows {
        return Err(Error::InvalidInput(format!(
            "{}: output gradient has {rows} columns, weight has {} rows",
            w.name, w.rows
        )));
    }
    let device = dy.device();
    crate::cpu::on_host(w, dy, &device, "output gradient", w.cols, |host| {
        input_grad(w, host, tokens)
    })
}
