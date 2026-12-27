// SPDX-License-Identifier: Apache-2.0

//! `matmul_input_grad` of the host kernels against the dense `dy · decode(W)` reference: one test
//! per served format (Q4_K, Q5_K and Q6_K through the kquant plugin, Q8_0 and Q2_0 in-crate, the
//! PQ2_0 ternary codec through the prism plugin), at one and seventeen tokens, plus the
//! `InvalidInput` shape rejection for a wrong `dy` width.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use burn::tensor::{Tensor, TensorData};
use half::f16;
use konyok_backend::{BackendCaps, open};
use konyok_core::{ErrorKind, SharedBytes};
use konyok_ops::{NumericsProfile, kernel::KernelCtx};
use konyok_quant::{QMatmulRegistry, QWeight, QuantFormat, QuantRegistry, decode_row, row_bytes};

/// Test weight width: a multiple of every served block size (256, 128, 64, 32).
const COLUMNS: usize = 512;
/// Test weight height.
const ROWS: usize = 64;
/// Gradient comparison tolerance: the f64 products are the same, only the summation order and
/// the single final rounding may differ.
const TOLERANCE: f32 = 1e-4;

/// A weight of `format` over `[ROWS, COLUMNS]`: deterministic bytes, sane f16 scales per format.
fn format_weight(label: &str, format: &'static dyn QuantFormat) -> QWeight {
    let (block_bytes, block_elems) = (format.block_bytes(), format.block_elems());
    let mut bytes: Vec<u8> = (0..ROWS * COLUMNS / block_elems * block_bytes)
        .map(|index| (index as u32).wrapping_mul(2_654_435_761).rotate_right(13) as u8)
        .collect();
    for block in bytes.chunks_exact_mut(block_bytes) {
        let scale = f16::from_f32(0.01).to_le_bytes();
        if label == "q6_k" {
            block[block_bytes - 2..].copy_from_slice(&scale);
        } else {
            block[..2].copy_from_slice(&scale);
            block[2..4].copy_from_slice(&f16::from_f32(0.004).to_le_bytes());
        }
    }
    QWeight {
        name: format!("w-{label}"),
        format,
        rows: ROWS,
        cols: COLUMNS,
        host: SharedBytes::from_vec(bytes),
        device: None,
        ternary: false,
    }
}

/// The reference: the dense `dy · decode(W)`, f64 sums over the rows, one final rounding.
fn dense_input_gradient(weight: &QWeight, dy: &[f32], tokens: usize) -> Vec<f32> {
    let per_row = row_bytes(weight.format, weight.cols).unwrap();
    let bytes = weight.host.as_slice();
    let mut dense = Vec::with_capacity(weight.rows * weight.cols);
    for row in 0..weight.rows {
        let start = row * per_row;
        let row_slice = &bytes[start..start + per_row];
        dense.extend(decode_row(weight.format, row_slice, weight.cols).unwrap());
    }
    let mut gradient = vec![0.0f32; tokens * weight.cols];
    for token in 0..tokens {
        for column in 0..weight.cols {
            let mut sum = 0.0f64;
            for row in 0..weight.rows {
                sum += f64::from(dy[token * weight.rows + row])
                    * f64::from(dense[row * weight.cols + column]);
            }
            gradient[token * weight.cols + column] = sum as f32;
        }
    }
    gradient
}

/// Both host kernels' `matmul_input_grad` against the dense reference, at one and seventeen
/// tokens, plus the shape rejection. A kernel that does not support the format is skipped;
/// `qmatmul_reference` supports every format, so it always runs.
fn check_gradient(format_id: &str) {
    konyok_core::link_plugins!(konyok_quant, konyok_format_kquant, konyok_format_prism);
    let format = QuantRegistry::require(format_id).unwrap();
    let weight = format_weight(format_id, format);
    let device = open(&"flex".parse().unwrap()).unwrap();
    let ctx = KernelCtx {
        caps: BackendCaps::default(),
        numerics: NumericsProfile::F32,
    };
    for tokens in [1usize, 17] {
        let dy: Vec<f32> = (0..tokens * ROWS)
            .map(|index| (index % 53) as f32 / 64.0 - 0.4)
            .collect();
        let want = dense_input_gradient(&weight, &dy, tokens);
        let dy_tensor = Tensor::<2>::from_data(TensorData::new(dy, [tokens, ROWS]), &device);
        let wide_dy = Tensor::<2>::from_data(
            TensorData::new(vec![0.25f32; tokens * (ROWS + 1)], [tokens, ROWS + 1]),
            &device,
        );
        for kernel_id in ["qmatmul_reference", "qmatmul_ggml_cpu"] {
            let kernel = QMatmulRegistry::require(kernel_id).unwrap();
            if !kernel.supports(format) {
                continue;
            }
            let got = kernel
                .matmul_input_grad(&weight, dy_tensor.clone(), &ctx)
                .unwrap()
                .try_to_vec_as::<f32>()
                .unwrap();
            assert_eq!(got.len(), want.len());
            for (position, (actual, expected)) in got.iter().zip(&want).enumerate() {
                assert!(
                    (actual - expected).abs() <= TOLERANCE * (1.0 + expected.abs()),
                    "{kernel_id} {format_id} t{tokens} c{position}: {actual:e} vs {expected:e}"
                );
            }
            let error = kernel
                .matmul_input_grad(&weight, wide_dy.clone(), &ctx)
                .unwrap_err();
            assert_eq!(
                error.kind(),
                ErrorKind::InvalidInput,
                "{kernel_id} {format_id}"
            );
        }
    }
}

#[test]
fn input_grad_q4() {
    check_gradient("q4_k");
}

#[test]
fn input_grad_q5() {
    check_gradient("q5_k");
}

#[test]
fn input_grad_q6() {
    check_gradient("q6_k");
}

#[test]
fn input_grad_q8() {
    check_gradient("q8_0");
}

#[test]
fn input_grad_affine() {
    check_gradient("q2_0");
}

#[test]
fn input_grad_ternary() {
    check_gradient("pq2_0");
}
