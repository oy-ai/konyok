// SPDX-License-Identifier: Apache-2.0

//! konyok-m2b GM10: `qmatmul_decoded_dense` is registered with no priority (chosen only by
//! `kernel_force.qmatmul`), supports every block format, and equals `qmatmul_dense` on decode
//! (≤ 8 rows, from the stored blocks) and prefill rows.
//!
//! Each side is held to the f64 dot of the decoded weights and the input, within the rounding of an
//! f32 sum. The decode rows are f32 products on every device. The matmul of the dense side runs on
//! tensor cores where CUDA has them (sm_80 on), which read both f32 operands as tf32 (10 mantissa
//! bits, ties away from zero): there its outputs may be the dot of the operands so rounded, within
//! the same bound.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

mod common;
use burn::tensor::{Tensor, TensorData};
use common::*;
use konyok_exec::f::dense_decoded::GEMV_MAX_TOKENS;
use konyok_ops::{KernelCtx, NumericsProfile};
use konyok_quant::{QMatmulKernel, QMatmulRegistry, QWeight, QuantRegistry};

/// `value` as tensor cores read it.
fn on_tensor_cores(value: f32) -> f32 {
    f32::from_bits((value.to_bits() + (1 << 12)) & !((1 << 13) - 1))
}

konyok_backend::with_cube! {
    /// Whether the matmul of `device` may read f32 operands as tf32.
    fn tensor_cores(device: &burn::tensor::Device) -> bool {
        use konyok_backend::cubecl::ir::{ElemType, FloatKind};
        let burn::backend::DispatchDevice::Cube(cube) = device.as_dispatch() else {
            return false;
        };
        let coarse = ElemType::Float(FloatKind::TF32);
        cube.client().properties().supports_type(coarse)
    }
}

konyok_backend::without_cube! {
    /// No CubeCL runtime in this build: no tensor cores.
    fn tensor_cores(_device: &burn::tensor::Device) -> bool {
        false
    }
}

/// How far `got` leaves the dot of `row` and `input`, both read through `read`, over the rounding
/// of an f32 sum of their products (at most 1 is within it).
fn excess(got: f32, row: &[f32], input: &[f32], read: fn(f32) -> f32) -> f64 {
    let products = row
        .iter()
        .zip(input)
        .map(|(&weight, &item)| f64::from(read(weight)) * f64::from(read(item)));
    let (want, size) = products.fold((0f64, 0f64), |(sum, size), product| {
        (sum + product, size + product.abs())
    });
    let bound = 2f64.powi(-24) * (row.len() + 1) as f64 * size;
    (f64::from(got) - want).abs() / bound
}

#[test]
fn equals_dense_and_is_opt_in() {
    let (device, caps) = dev();
    let k = QMatmulRegistry::require("qmatmul_decoded_dense").unwrap();
    let ctx = KernelCtx {
        caps,
        numerics: NumericsProfile::F32,
    };
    assert_eq!(k.priority(&ctx), None);
    let rounds = tensor_cores(&device);
    let (rows, cols) = (16, 64);
    for id in ["q8_0", "f32"] {
        let fmt = QuantRegistry::require(id).unwrap();
        assert!(k.supports(fmt), "{id}");
        let w = seeded(rows * cols, 3, 0.5);
        let bytes: Vec<u8> = if id == "f32" {
            w.iter().flat_map(|x| x.to_le_bytes()).collect()
        } else {
            let (be, bb) = (fmt.block_elems(), fmt.block_bytes());
            let mut b = vec![0u8; w.len() / be * bb];
            for (x, o) in w.chunks(be).zip(b.chunks_mut(bb)) {
                fmt.encode_block(x, o).unwrap();
            }
            b
        };
        let qw = QWeight {
            name: "w".into(),
            format: fmt,
            rows,
            cols,
            host: konyok_core::SharedBytes::from_vec(bytes),
            device: None,
            ternary: false,
        };
        let decoded = konyok_quant::dense::decode_dense(&qw).unwrap();
        let dense = konyok_quant::dense::DenseQMatmul;
        for t in [1, 3, 8, 9] {
            let input = seeded(t * cols, 4, 1.0);
            let x = Tensor::<2>::from_data(TensorData::new(input.clone(), [t, cols]), &device);
            let p = k.prepare_device(&qw, &device).unwrap();
            let got = k.matmul_prepared(&qw, p.as_ref(), x.clone(), &ctx).unwrap();
            let dp = dense.prepare_device(&qw, &device).unwrap();
            let want = dense.matmul_prepared(&qw, dp.as_ref(), x, &ctx).unwrap();
            let (got, want) = (
                konyok_ops::tensor::to_host(got).unwrap(),
                konyok_ops::tensor::to_host(want).unwrap(),
            );
            assert_eq!([got.len(), want.len()], [t * rows; 2]);
            let from_blocks = t <= GEMV_MAX_TOKENS && fmt.block_elems() > 1;
            for index in 0..t * rows {
                let (item, row) = (&input[index / rows * cols..][..cols], index % rows);
                let row = &decoded[row * cols..][..cols];
                for (side, value, products) in [
                    ("decoded", got[index], from_blocks),
                    ("dense", want[index], false),
                ] {
                    let mut off = excess(value, row, item, |value| value);
                    if off > 1.0 && !products && rounds {
                        off = excess(value, row, item, on_tensor_cores);
                    }
                    assert!(
                        off <= 1.0,
                        "{id} t{t} {side} {index}: {value} is {off} bounds off"
                    );
                }
            }
        }
    }
}
