// SPDX-License-Identifier: Apache-2.0

//! `qmatmul_kquant_dense`: k-quant weights decoded once to a dense f32 matrix, multiplied by
//! konyok-quant's `qmatmul_dense` (whose decode is format-generic: `konyok_quant::decode_row`). Only the
//! format filter differs, so every numeric property of `qmatmul_dense` holds: f32 GEMM order
//! (equal to the f64-accumulated reference up to f32 rounding noise), input-differentiable.

use crate::{Q4K, Q5_1, Q5K, Q6K};
use burn::tensor::{Device, Tensor};
use konyok_core::{Plugin, Result, register};
use konyok_ops::NumericsProfile;
use konyok_ops::kernel::{KernelCtx, KernelPlugin};
use konyok_quant::dense::DenseQMatmul;
use konyok_quant::{QMatmulKernel, QMatmulRegistry, QWeight, QuantFormat};

/// The kernel (see the module docs).
#[derive(Debug)]
pub struct KQuantDense;

impl KQuantDense {
    pub const ID: &'static str = "qmatmul_kquant_dense";
}

impl Plugin for KQuantDense {
    fn id(&self) -> &'static str {
        Self::ID
    }
    fn description(&self) -> &'static str {
        "Q4_K/Q5_K/Q6_K decoded once to dense f32 + qmatmul_dense's GEMM (F32 / TorchF32)"
    }
}

impl KernelPlugin for KQuantDense {
    fn priority(&self, ctx: &KernelCtx) -> Option<i32> {
        DenseQMatmul.priority(ctx)
    }
    fn reproduces(&self, profile: NumericsProfile) -> bool {
        DenseQMatmul.reproduces(profile)
    }
}

fn is_kquant(format: &dyn QuantFormat) -> bool {
    let id = format.id();
    [Q4K.id(), Q5K.id(), Q6K.id(), Q5_1.id()].contains(&id)
}

impl QMatmulKernel for KQuantDense {
    fn supports(&self, format: &dyn QuantFormat) -> bool {
        is_kquant(format)
    }

    fn input_differentiable(&self) -> bool {
        DenseQMatmul.input_differentiable()
    }

    fn prepare_device(&self, w: &QWeight, device: &Device) -> Result<Option<Tensor<2>>> {
        DenseQMatmul.prepare_device(w, device)
    }

    fn matmul(&self, w: &QWeight, x: Tensor<2>, ctx: &KernelCtx) -> Result<Tensor<2>> {
        DenseQMatmul.matmul(w, x, ctx)
    }

    fn matmul_prepared(
        &self,
        w: &QWeight,
        prepared: Option<&Tensor<2>>,
        x: Tensor<2>,
        ctx: &KernelCtx,
    ) -> Result<Tensor<2>> {
        DenseQMatmul.matmul_prepared(w, prepared, x, ctx)
    }

    fn matmul_input_grad(&self, w: &QWeight, dy: Tensor<2>, ctx: &KernelCtx) -> Result<Tensor<2>> {
        DenseQMatmul.matmul_input_grad(w, dy, ctx)
    }
}

register!(QMatmulRegistry, KQuantDense);

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used)]
    use super::*;
    use burn::tensor::TensorData;
    use konyok_core::SharedBytes;
    use konyok_quant::QuantRegistry;

    /// Pseudo-random blocks with sane f16 scales where each format keeps them.
    fn weight(fmt: &str, rows: usize, cols: usize) -> QWeight {
        let f = QuantRegistry::require(fmt).unwrap();
        let bb = f.block_bytes();
        let mut bytes: Vec<u8> = (0..rows * cols / 256 * bb)
            .map(|i| (i as u32).wrapping_mul(2_654_435_761).rotate_right(13) as u8)
            .collect();
        for blk in bytes.chunks_exact_mut(bb) {
            let d = half::f16::from_f32(0.01).to_le_bytes();
            if fmt == "q6_k" {
                blk[bb - 2..].copy_from_slice(&d);
            } else {
                blk[..2].copy_from_slice(&d);
                blk[2..4].copy_from_slice(&half::f16::from_f32(0.004).to_le_bytes());
            }
        }
        QWeight {
            name: format!("w-{fmt}"),
            format: f,
            rows,
            cols,
            host: SharedBytes::from_vec(bytes),
            device: None,
            ternary: false,
        }
    }

    /// f32 accumulation against the f64 reference: the tolerance follows the magnitude of the
    /// terms.
    #[test]
    fn prepared_and_unprepared_match_the_reference() {
        let dev = konyok_backend::open(&"flex".parse().unwrap()).unwrap();
        let reference = QMatmulRegistry::require("qmatmul_reference").unwrap();
        for p in [NumericsProfile::F32, NumericsProfile::TorchF32] {
            let ctx = KernelCtx {
                caps: Default::default(),
                numerics: p,
            };
            for (fmt, rows, cols, tokens) in [
                ("q4_k", 17, 512, 3),
                ("q5_k", 33, 768, 5),
                ("q6_k", 16, 256, 1),
            ] {
                let w = weight(fmt, rows, cols);
                let xs: Vec<f32> = (0..tokens * cols)
                    .map(|i| ((i * 31 % 97) as f32 - 48.0) / 50.0)
                    .collect();
                let x =
                    || Tensor::<2>::from_data(TensorData::new(xs.clone(), [tokens, cols]), &dev);
                let host = |t: Tensor<2>| t.into_data().try_into_vec_as::<f32>().unwrap();
                let want = host(reference.matmul(&w, x(), &ctx).unwrap());
                let prepared = KQuantDense.prepare_device(&w, &dev).unwrap();
                let a = host(
                    KQuantDense
                        .matmul_prepared(&w, prepared.as_ref(), x(), &ctx)
                        .unwrap(),
                );
                let b = host(KQuantDense.matmul(&w, x(), &ctx).unwrap());
                let dense = konyok_quant::dense::decode_dense(&w).unwrap();
                for (i, r) in want.iter().enumerate() {
                    let (t, row) = (i / rows, i % rows);
                    let mag: f32 = (0..cols)
                        .map(|c| (dense[row * cols + c] * xs[t * cols + c]).abs())
                        .sum();
                    let tol = 1e-6 + 2e-6 * mag;
                    assert!(
                        (a[i] - r).abs() <= tol,
                        "{fmt} {p:?} prepared [{i}] {} vs {r}",
                        a[i]
                    );
                    assert!((b[i] - r).abs() <= tol, "{fmt} {p:?} [{i}] {} vs {r}", b[i]);
                }
            }
        }
    }

    #[test]
    fn claims_only_kquants_and_only_f32_profiles() {
        assert!(KQuantDense.supports(&Q5K));
        assert!(!KQuantDense.supports(QuantRegistry::require("bf16").unwrap()));
        assert!(!KQuantDense.reproduces(NumericsProfile::GgmlCpu));
        assert!(!KQuantDense.reproduces(NumericsProfile::GgmlCuda));
    }
}
