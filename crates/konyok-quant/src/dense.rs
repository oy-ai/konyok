// SPDX-License-Identifier: Apache-2.0

//! `qmatmul_dense`: plain (F16 / BF16 / F32) weights decoded once at load into a dense f32 device
//! matrix, multiplied with burn's matmul (on Flex: the `gemm` crate, threaded and SIMD).
//!
//! This is the `F32` / `TorchF32` fast path: what torch does on CPU for an fp32 model loaded from F16
//! weights (Laya's reference, ARCHITECTURE.md §5.2) — one f32 GEMM per linear, not a per-row dot.
//! The f32 summation order is the GEMM's (blocked), so results equal the f64-accumulated reference
//! to f32 rounding noise, not bit for bit (no kernel reproduces MKL's order either).
//!
//! The dense matrix is stored transposed (`[cols, rows]`, contiguous) so `x · Wᵀ` is one plain
//! matmul. Memory: 4 bytes per weight (2x the F16 file). Burn ops on the input's device, so the
//! output carries the autodiff graph to `x` ([`QMatmulKernel::input_differentiable`]): Laya's head
//! LoRA trains through it.
//!
//! Without the prepared matrix ([`QMatmulKernel::matmul`] called directly, e.g. by conformance tests)
//! the weight is decoded per call: correct, slow.

use crate::{BlockCodec, QMatmulKernel, QMatmulRegistry, QWeight, QuantFormat};
use burn::tensor::{Device, Tensor, TensorData};
use konyok_core::{DType, Error, Plugin, Result, register};
use konyok_ops::NumericsProfile;
use konyok_ops::kernel::{KernelCtx, KernelPlugin};

/// Priority: above every generic kernel (reference 0, host 10, generic CubeCL 50) under the
/// profiles it reproduces; it never claims the ggml profiles.
pub const PRIORITY_DENSE: i32 = 60;

/// The dense f32 kernel (see the module docs).
#[derive(Debug)]
pub struct DenseQMatmul;

impl DenseQMatmul {
    pub const ID: &'static str = "qmatmul_dense";
}

impl Plugin for DenseQMatmul {
    fn id(&self) -> &'static str {
        Self::ID
    }
    fn description(&self) -> &'static str {
        "plain F16/BF16/F32 weights decoded once to a dense f32 device matrix + burn matmul (F32 / TorchF32)"
    }
}

impl KernelPlugin for DenseQMatmul {
    fn priority(&self, _ctx: &KernelCtx) -> Option<i32> {
        Some(PRIORITY_DENSE)
    }
    fn reproduces(&self, profile: NumericsProfile) -> bool {
        matches!(profile, NumericsProfile::F32 | NumericsProfile::TorchF32)
    }
}

/// Decode `w` to a dense row-major `[rows, cols]` vector (sizes validated).
pub fn decode_dense(w: &QWeight) -> Result<Vec<f32>> {
    let rb = crate::row_bytes(w.format, w.cols)?;
    let need = rb
        .checked_mul(w.rows)
        .ok_or_else(|| Error::Format(format!("{}: weight size overflows", w.name)))?;
    let bytes = w.host.as_slice();
    if bytes.len() < need {
        return Err(Error::Format(format!(
            "{}: weight needs {need} bytes, have {}",
            w.name,
            bytes.len()
        )));
    }
    let mut out = Vec::with_capacity(w.rows * w.cols);
    for r in 0..w.rows {
        out.extend(crate::decode_row(
            w.format,
            &bytes[r * rb..(r + 1) * rb],
            w.cols,
        )?);
    }
    Ok(out)
}

/// `Wᵀ` row-major (`[cols, rows]`) on the host.
fn transposed_host(w: &QWeight) -> Result<Vec<f32>> {
    let dense = decode_dense(w)?;
    let (rows, cols) = (w.rows, w.cols);
    let mut t = vec![0.0f32; dense.len()];
    for r in 0..rows {
        for c in 0..cols {
            t[c * rows + r] = dense[r * cols + c];
        }
    }
    Ok(t)
}

/// `Wᵀ` (`[cols, rows]`) on `device`.
fn transposed(w: &QWeight, device: &Device) -> Result<Tensor<2>> {
    Ok(Tensor::<2>::from_data(
        TensorData::new(transposed_host(w)?, [w.cols, w.rows]),
        device,
    ))
}

/// Shape of the prepared matrix in the host-GEMM panel layout (`konyok_ops::host_gemm::pack` of
/// `Wᵀ`): `[ceil(rows / 16) · cols, 16]`. (For `rows == 16` it equals `[cols, rows]`, and so do
/// the values: the two layouts coincide.)
fn packed_dims(w: &QWeight) -> [usize; 2] {
    [w.rows.div_ceil(16) * w.cols, 16]
}

/// Whether weights on `device` are prepared in the panel layout: the plain Flex device on an
/// AVX2 + FMA CPU, where `konyok_ops::host_gemm` multiplies. Packing once at prepare time spares a
/// short input the copy of the whole weight on every call.
fn packs_on(device: &Device) -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        konyok_backend::is_flex(device) && konyok_ops::host_gemm::available()
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        let _ = device;
        false
    }
}

/// `x · W` with `W` prepared packed: on the host when `x` is a plain Flex tensor (both borrowed);
/// otherwise (an autodiff input: training) the panels are unpacked to `Wᵀ` on `x`'s device first.
fn packed_matmul(w: &QWeight, packed: &Tensor<2>, x: Tensor<2>) -> Result<Tensor<2>> {
    let ([m, k], n) = (x.dims(), w.rows);
    #[cfg(target_arch = "x86_64")]
    {
        let y = konyok_backend::with_flex_f32(&x, |xs| {
            konyok_backend::with_flex_f32(packed, |ps| {
                let mut out = vec![0.0f32; m * n];
                konyok_ops::host_gemm::matmul_packed(xs, m, k, ps, n, &mut out).map(|()| out)
            })
        })
        .flatten();
        if let Some(y) = y {
            return Ok(Tensor::from_data(TensorData::new(y?, [m, n]), &x.device()));
        }
        let host = packed
            .clone()
            .into_data()
            .try_into_vec_as::<f32>()
            .map_err(|e| Error::Backend(format!("{}: reading packed weight: {e:?}", w.name)))?;
        let wt = konyok_ops::host_gemm::unpack(&host, k, n)?;
        let wt = Tensor::<2>::from_data(TensorData::new(wt, [k, n]), &x.device());
        Ok(x.matmul(wt))
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        let _ = (packed, x, m, k, n);
        Err(Error::Internal(format!(
            "{}: packed weight off x86-64",
            w.name
        )))
    }
}

/// `Error::InvalidInput` unless the columns of `x` fit `w`.
pub fn check_input(w: &QWeight, x: &Tensor<2>) -> Result<()> {
    let [_, cols] = x.dims();
    if cols != w.cols {
        return Err(Error::InvalidInput(format!(
            "{}: input has {cols} columns, weight has {}",
            w.name, w.cols
        )));
    }
    Ok(())
}

/// `Error::InvalidInput` unless the columns of the output gradient `dy` fit the rows of `w`.
pub fn check_output_grad(w: &QWeight, dy: &Tensor<2>) -> Result<()> {
    let [_, rows] = dy.dims();
    if rows != w.rows {
        return Err(Error::InvalidInput(format!(
            "{}: output gradient has {rows} columns, weight has {} rows",
            w.name, w.rows
        )));
    }
    Ok(())
}

/// `wt` moved to `x`'s device when they differ (an autodiff input against a plain weight: the
/// move only wraps the tensor).
fn aligned(wt: &Tensor<2>, x: &Tensor<2>) -> Tensor<2> {
    let dx = x.device();
    if wt.device() == dx {
        wt.clone()
    } else {
        wt.clone().to_device(&dx)
    }
}

/// `x · wt` on the host when both are contiguous f32 on the plain Flex device (borrowed, no copy):
/// [`konyok_ops::host::matmul`], row blocks on every rayon thread. `None` elsewhere (autodiff inputs,
/// CubeCL devices), where burn's matmul runs.
fn host_matmul(x: &Tensor<2>, wt: &Tensor<2>) -> Option<Result<Tensor<2>>> {
    let ([m, k], [_, n]) = (x.dims(), wt.dims());
    let y = konyok_backend::with_flex_f32(x, |xs| {
        konyok_backend::with_flex_f32(wt, |ws| konyok_ops::host::matmul(xs, m, k, ws, n))
    })??;
    Some(y.map(|v| Tensor::from_data(TensorData::new(v, [m, n]), &x.device())))
}

impl QMatmulKernel for DenseQMatmul {
    fn supports(&self, format: &dyn QuantFormat) -> bool {
        matches!(
            format.codec(),
            BlockCodec::Plain(DType::F16 | DType::BF16 | DType::F32)
        )
    }

    fn input_differentiable(&self) -> bool {
        true
    }

    fn prepare_device(&self, w: &QWeight, device: &Device) -> Result<Option<Tensor<2>>> {
        #[cfg(target_arch = "x86_64")]
        if packs_on(device) && w.rows != 16 {
            let packed = konyok_ops::host_gemm::pack(&transposed_host(w)?, w.cols, w.rows)?;
            return Ok(Some(Tensor::<2>::from_data(
                TensorData::new(packed, packed_dims(w)),
                device,
            )));
        }
        transposed(w, device).map(Some)
    }

    fn matmul(&self, w: &QWeight, x: Tensor<2>, _ctx: &KernelCtx) -> Result<Tensor<2>> {
        check_input(w, &x)?;
        let wt = transposed(w, &x.device())?;
        Ok(x.matmul(wt))
    }

    fn matmul_prepared(
        &self,
        w: &QWeight,
        prepared: Option<&Tensor<2>>,
        x: Tensor<2>,
        ctx: &KernelCtx,
    ) -> Result<Tensor<2>> {
        let Some(wt) = prepared else {
            return self.matmul(w, x, ctx);
        };
        check_input(w, &x)?;
        if wt.dims() != [w.cols, w.rows] && wt.dims() == packed_dims(w) && packs_on(&wt.device()) {
            return packed_matmul(w, wt, x);
        }
        if wt.dims() != [w.cols, w.rows] {
            return Err(Error::Internal(format!(
                "{}: prepared matrix {:?}, expected [{}, {}]",
                w.name,
                wt.dims(),
                w.cols,
                w.rows
            )));
        }
        if let Some(y) = host_matmul(&x, wt) {
            return y;
        }
        Ok(x.clone().matmul(aligned(wt, &x)))
    }

    fn matmul_input_grad(&self, w: &QWeight, dy: Tensor<2>, _ctx: &KernelCtx) -> Result<Tensor<2>> {
        check_output_grad(w, &dy)?;
        let wt = transposed(w, &dy.device())?;
        Ok(dy.matmul(wt.transpose()))
    }
}

register!(QMatmulRegistry, DenseQMatmul);

#[cfg(test)]
mod tests {
    use super::*;
    use crate::QuantRegistry;
    use crate::matmul::ReferenceQMatmul;

    fn weight(fmt: &str, rows: usize, cols: usize) -> QWeight {
        let f = QuantRegistry::require(fmt).unwrap();
        let vals: Vec<f32> = (0..rows * cols)
            .map(|i| ((i * 37 % 101) as f32 - 50.0) / 64.0)
            .collect();
        let bytes: Vec<u8> = match fmt {
            "f16" => vals
                .iter()
                .flat_map(|v| half::f16::from_f32(*v).to_le_bytes())
                .collect(),
            _ => vals.iter().flat_map(|v| v.to_le_bytes()).collect(),
        };
        QWeight {
            name: "w".into(),
            format: f,
            rows,
            cols,
            host: konyok_core::SharedBytes::from_vec(bytes),
            device: None,
            ternary: false,
        }
    }

    /// On Flex + AVX2 the weight is prepared in the host-GEMM panel layout, except for 16 rows,
    /// where the two layouts coincide.
    #[test]
    fn prepared_equals_reference_and_unprepared() {
        let dev = konyok_backend::open(&"flex".parse().unwrap()).unwrap();
        let ctx = KernelCtx {
            caps: Default::default(),
            numerics: NumericsProfile::TorchF32,
        };
        for (fmt, rows, cols, m) in [
            ("f16", 7, 33, 3),
            ("f32", 7, 33, 3),
            ("f32", 16, 20, 5),
            ("f16", 40, 70, 150),
        ] {
            let w = weight(fmt, rows, cols);
            let xv: Vec<f32> = (0..m * cols).map(|i| (i as f32 * 0.37).sin()).collect();
            let x = Tensor::<2>::from_data(TensorData::new(xv, [m, cols]), &dev);
            let want = ReferenceQMatmul
                .matmul(&w, x.clone(), &ctx)
                .unwrap()
                .try_to_vec_as::<f32>()
                .unwrap();
            let p = DenseQMatmul.prepare_device(&w, &dev).unwrap();
            let want_dims = if packs_on(&dev) && rows != 16 {
                packed_dims(&w)
            } else {
                [cols, rows]
            };
            assert_eq!(p.as_ref().unwrap().dims(), want_dims);
            for got in [
                DenseQMatmul.matmul_prepared(&w, p.as_ref(), x.clone(), &ctx),
                DenseQMatmul.matmul(&w, x.clone(), &ctx),
            ] {
                let got = got.unwrap().try_to_vec_as::<f32>().unwrap();
                for (a, b) in got.iter().zip(&want) {
                    assert!((a - b).abs() <= 1e-5 * (1.0 + b.abs()), "{fmt}: {a} vs {b}");
                }
            }
        }
    }

    #[test]
    fn selection_and_bad_shapes() {
        let ctx = |numerics| KernelCtx {
            caps: Default::default(),
            numerics,
        };
        assert!(DenseQMatmul.reproduces(NumericsProfile::TorchF32));
        assert!(!DenseQMatmul.reproduces(NumericsProfile::GgmlCpu));
        assert!(DenseQMatmul.supports(QuantRegistry::require("f16").unwrap()));
        assert!(!DenseQMatmul.supports(QuantRegistry::require("q8_0").unwrap()));
        let dev = konyok_backend::open(&"flex".parse().unwrap()).unwrap();
        let w = weight("f32", 4, 8);
        let x = Tensor::<2>::zeros([2, 9], &dev);
        assert!(
            DenseQMatmul
                .matmul_prepared(&w, None, x, &ctx(NumericsProfile::F32))
                .is_err()
        );
    }
}
