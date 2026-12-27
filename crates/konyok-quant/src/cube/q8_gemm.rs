// SPDX-License-Identifier: Apache-2.0

//! `#[konyok_kernel]` harness of the Q8-mode GEMM ([`super::kernels::qgemm_q8`]: Q8_1 activations,
//! `dp4a` chunk sums, `acc = fma(d_w·d_a, isum, acc)` in chunk order) for the codecs it serves
//! (`q8_0`: symmetric int8, `q2_0`: 2-bit affine). Production = [`super::launch`] in Q8 mode
//! (the `GgmlCuda` profile's GEMM, > [`super::kernels::GEMV_MAX_TOKENS`] tokens); the knob is
//! the tokens per thread `tt` ([`super::with_gemm_tt`]; production: [`super::gemm_tt`]). The
//! reference is the documented order ([`super::order::gemm_q8_row`]) in f32, which the kernel
//! matches bit for bit, so `err` is 0 on every device for `q8_0`. (`q2_0` is declared out: on
//! Metal its t21 / t40 cases drift from the documented order by up to 6.6e-5 of `Σ|terms|`,
//! while cube-cpu is exact; `gemm_is_exactly_its_documented_order` only runs on cube-cpu.)

use super::{CubeCodec, GemvKernel, MODE_Q8, into_contiguous, order, to_cube, to_cube_f};
use crate::QuantRegistry;
use crate::act::quantize_q8_1_cuda;
use burn::tensor::{Device, Tensor, TensorData};
use konyok_backend::burn_cubecl::tensor::CubeTensor;
use konyok_core::{Error, Result};
use konyok_kernel::{Case, Config, Reference, Rng, Work};

/// One Q8-mode GEMM case: random blocks (f16 scale in the first two bytes of each block),
/// random activations, both on the device.
#[derive(Debug)]
pub struct QGemmProblem {
    codec: CubeCodec,
    rows: usize,
    k: usize,
    tokens: usize,
    rb: usize,
    w: Vec<u8>,
    x: Vec<f32>,
    wc: CubeTensor,
    xc: CubeTensor,
}

impl konyok_kernel::Problem for QGemmProblem {
    fn new(dev: &Device, case: &Case, rng: &mut Rng) -> Result<Self> {
        if !konyok_ops::cube::is_cube(dev) {
            return Err(Error::Unsupported("Q8 GEMM: not a cube device".into()));
        }
        let fmt = QuantRegistry::get(case.fmt).ok_or_else(|| {
            Error::Unsupported(format!("Q8 GEMM: format {} not linked", case.fmt))
        })?;
        let codec = CubeCodec::of(fmt).ok_or_else(|| {
            Error::Unsupported(format!("Q8 GEMM: no cube codec for {}", case.fmt))
        })?;
        let (rows, k, tokens) = (case.rows, case.cols, case.tokens);
        if tokens <= super::kernels::GEMV_MAX_TOKENS || !k.is_multiple_of(fmt.block_elems()) {
            return Err(Error::InvalidInput(format!("Q8 GEMM {rows}x{k} t{tokens}")));
        }
        let bb = fmt.block_bytes();
        let rb = k / fmt.block_elems() * bb;
        let mut w = rng.bytes(rows * rb);
        for blk in w.chunks_exact_mut(bb) {
            let d = half::f16::from_f32(0.01 + 0.04 * rng.unit());
            blk[..2].copy_from_slice(&d.to_le_bytes());
        }
        let x = rng.activations(tokens * k);
        let wc = to_cube(super::upload_words(&w, dev), "Q8 GEMM weight")?;
        let xt = Tensor::<2>::from_data(TensorData::new(x.clone(), [tokens, k]), dev);
        let xc = into_contiguous(to_cube_f(xt, "Q8 GEMM x")?);
        Ok(QGemmProblem {
            codec,
            rows,
            k,
            tokens,
            rb,
            w,
            x,
            wc,
            xc,
        })
    }

    fn launch(&self, config: Option<&Config>, _i: u64) -> Result<CubeTensor> {
        let tt = match config {
            Some(c) => Some(
                c.get(super::kernels::QGEMM_Q8_KNOBS, "tt")
                    .ok_or_else(|| Error::InvalidInput(c.label.clone()))?,
            ),
            None => None,
        };
        super::with_gemm_tt(tt, || {
            super::launch(
                self.codec,
                MODE_Q8,
                &self.wc,
                &self.xc,
                self.rows,
                self.k,
                self.tokens,
                self.rb,
                GemvKernel::Auto,
                None,
            )
        })
    }

    fn work(&self) -> Work {
        Work {
            bytes: (self.rows * self.rb + 4 * self.tokens * (self.k + self.rows)) as f64,
            flops: 2.0 * (self.rows * self.k * self.tokens) as f64,
        }
    }
}

/// The documented order ([`order::gemm_q8_row`]) per output; the scale is
/// `Σ_chunks |d_w·d_a| · Σ |w·q|`.
pub fn reference(p: &QGemmProblem) -> Reference {
    let mut r = Reference::default();
    for t in 0..p.tokens {
        let a = quantize_q8_1_cuda(&p.x[t * p.k..(t + 1) * p.k]);
        for row in 0..p.rows {
            let wr = &p.w[row * p.rb..(row + 1) * p.rb];
            let mut mag = 0f64;
            for (c, y) in a.iter().enumerate() {
                let (dw, codes) = order::chunk(p.codec, wr, c);
                let s: i64 = codes
                    .iter()
                    .zip(&y.qs)
                    .map(|(&w, &q)| i64::from((w * i32::from(q)).abs()))
                    .sum();
                mag += f64::from((dw * y.d).abs()) * s as f64;
            }
            r.exact.push(f64::from(order::gemm_q8_row(p.codec, wr, &a)));
            r.mag.push(mag.max(1e-30));
        }
    }
    r
}
