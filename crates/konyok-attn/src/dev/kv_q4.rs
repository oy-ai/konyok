// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Andrei Iashchak and oy-ai contributors

//! Asymmetric 4-bit quantization of KV cache rows: one row (one token, one head) of f32 values
//! becomes `ceil(len / 2)` bytes — two levels per byte, the even index in the low nibble — with a
//! per-row `scale` and `min`, a value being `min + level * scale` for a level of `0..=15`. A row
//! then costs a quarter of its f32 size. [`kv_format_at`] picks the storage per context length:
//! rows below the quantization start, and any row in exact mode, stay [`KvFormat::Full`]; later
//! rows become [`KvFormat::Q4`]. [`q4_dequant_value`] is the device twin of one dequantization
//! step, the piece a split-K decode kernel calls per value of the row it dequantizes.

use konyok_backend::cubecl;
use cubecl::prelude::*;

/// The storage format of the KV rows of a sequence at a context length.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum KvFormat {
    /// Full-precision f32 rows.
    Full,
    /// 4-bit asymmetric rows: two levels per byte plus a per-row `scale` and `min`.
    Q4,
}

/// The format the KV rows of a context of `ctx_tokens` tokens are stored in: [`KvFormat::Full`]
/// while the context stays below `start` tokens and always when `exact` is set, [`KvFormat::Q4`]
/// from `start` tokens on, so a short prompt never loses precision.
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn kv_format_at(ctx_tokens: usize, start: usize, exact: bool) -> KvFormat {
    if exact || ctx_tokens < start {
        KvFormat::Full
    } else {
        KvFormat::Q4
    }
}

/// Quantizes one KV row to 4-bit asymmetric levels: the row minimum and maximum give `min` and
/// `scale = (max - min) / 15`, every value rounds (in f64) to the nearest level `0..=15` of
/// `min + level * scale`, and two levels share one byte — the even index in the low nibble, the
/// odd one in the high nibble. Returns the packed bytes, the scale and the minimum; an empty row
/// gives no bytes, a constant row gives `scale = 0.0` and zero levels.
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn quant_q4(row: &[f32]) -> (Vec<u8>, f32, f32) {
    if row.is_empty() {
        return (Vec::new(), 0.0, 0.0);
    }
    let mut low = f32::INFINITY;
    let mut high = f32::NEG_INFINITY;
    for &value in row {
        if value < low {
            low = value;
        }
        if value > high {
            high = value;
        }
    }
    let span = high - low;
    let scale = if span > 0.0 { span / 15.0 } else { 0.0 };
    let packed = row
        .chunks(2)
        .map(|pair| {
            let mut byte = 0u8;
            for (slot, &value) in pair.iter().enumerate() {
                let level = if scale > 0.0 {
                    let shifted = (f64::from(value) - f64::from(low)) / f64::from(scale);
                    shifted.round() as i64
                } else {
                    0
                };
                byte |= (level.clamp(0, 15) as u8) << (4 * slot);
            }
            byte
        })
        .collect();
    (packed, scale, low)
}

/// Dequantizes `len` values (at most `2 * packed.len()`) from the bytes [`quant_q4`] produced:
/// within each byte the even index is the low nibble and the odd one the high nibble, and each
/// level `0..=15` becomes `level * scale + min`, the same expression [`q4_dequant_value`] runs on
/// the device.
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn dequant_q4(packed: &[u8], len: usize, scale: f32, min: f32) -> Vec<f32> {
    let mut values = Vec::with_capacity(len.min(packed.len() * 2));
    for (index, &byte) in packed.iter().enumerate() {
        let base = 2 * index;
        if base < len {
            values.push((byte & 0x0F) as f32 * scale + min);
        }
        if base + 1 < len {
            values.push(((byte >> 4) & 0x0F) as f32 * scale + min);
        }
    }
    values
}

/// One value of a row dequantization on the device: the level `0..=15`, carried as an `i32` that
/// holds one byte of the packed row, becomes `level * scale + min`. A split-K decode kernel calls
/// it per value of the row it dequantizes.
#[cube]
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn q4_dequant_value(quantized: i32, scale: f32, min: f32) -> f32 {
    f32::cast_from(quantized) * scale + min
}

/// The device-side dequantization of one row, the tests of this file drive it through.
#[cfg_attr(not(test), allow(dead_code))]
mod kernel {
    use super::cubecl;
    use cubecl::prelude::*;

    /// Dequantizes `row_len` packed values — one byte per `i32` element, two levels per byte, the
    /// even index in the low nibble — into `out`, one unit per value.
    #[cube(launch)]
    #[allow(clippy::too_many_arguments)]
    pub fn q4_dequant_row_kernel(
        packed: &Tensor<i32>,
        out: &mut Tensor<f32>,
        scale: f32,
        min: f32,
        #[comptime] row_len: usize,
    ) {
        let index = UNIT_POS as usize;
        if index < row_len {
            let byte = packed[index / 2];
            let quantized = if index.is_multiple_of(2) {
                byte & 0x0F
            } else {
                (byte >> 4) & 0x0F
            };
            out[index] = crate::dev::kv_q4::q4_dequant_value(quantized, scale, min);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testutil::data;
    use burn::tensor::{Int, Tensor, TensorData};
    use konyok_backend::burn_cubecl::CubeBackend;

    /// The round trip stays within half a scale step per element (the nearest of 16 levels across
    /// the row span); the slack terms are the f32 rounding of the reconstructed value and the f64
    /// quotient of the level, both far below a step.
    #[test]
    fn kv_q4_round_trip_bound() {
        for (seed, len) in [(1u32, 8usize), (2, 64), (3, 127), (4, 128)] {
            let row = data(len, seed);
            let (packed, scale, min) = quant_q4(&row);
            assert_eq!(packed.len(), len.div_ceil(2));
            let mut low = f32::INFINITY;
            let mut high = f32::NEG_INFINITY;
            for &value in &row {
                if value < low {
                    low = value;
                }
                if value > high {
                    high = value;
                }
            }
            assert_eq!(min.to_bits(), low.to_bits());
            assert!(scale > 0.0);
            let span = f64::from(high) - f64::from(low);
            assert!((f64::from(scale) * 15.0 - span).abs() <= 1e-5 * span);
            let values = dequant_q4(&packed, len, scale, min);
            assert_eq!(values.len(), len);
            for (index, (&value, &recovered)) in row.iter().zip(&values).enumerate() {
                let error = (f64::from(value) - f64::from(recovered)).abs();
                let slack = f64::from(f32::EPSILON)
                    * (f64::from(value).abs() + f64::from(min).abs() + 16.0 * f64::from(scale))
                    + f64::from(scale) * 1e-12;
                assert!(
                    error <= f64::from(scale) / 2.0 + slack,
                    "element {index}: error {error} beyond half a scale step"
                );
            }
        }
    }

    /// A constant row has no span: `scale` 0, every level 0, and the dequantization returns the
    /// constant bit for bit.
    #[test]
    fn kv_q4_constant_row() {
        for constant in [-1.5f32, 0.0, 2.25] {
            for len in [7usize, 16] {
                let row = vec![constant; len];
                let (packed, scale, min) = quant_q4(&row);
                assert_eq!(scale, 0.0);
                assert_eq!(min.to_bits(), constant.to_bits());
                assert!(packed.iter().all(|&byte| byte == 0));
                let values = dequant_q4(&packed, len, scale, min);
                assert_eq!(values.len(), len);
                assert!(values
                    .iter()
                    .all(|&value| value.to_bits() == constant.to_bits()));
            }
        }
    }

    /// Below `start` tokens the rows stay full precision, from `start` on they are q4.
    #[test]
    fn kv_q4_delayed_start() {
        let start = 16;
        for ctx_tokens in 0..start {
            assert_eq!(kv_format_at(ctx_tokens, start, false), KvFormat::Full);
        }
        for ctx_tokens in start..start + 256 {
            assert_eq!(kv_format_at(ctx_tokens, start, false), KvFormat::Q4);
        }
        assert_eq!(kv_format_at(0, 0, false), KvFormat::Q4);
        assert_eq!(kv_format_at(4096, 0, false), KvFormat::Q4);
    }

    /// Exact mode never quantizes, whatever the context length and the start.
    #[test]
    fn kv_q4_exact_never_quantizes() {
        for ctx_tokens in 0..1024 {
            assert_eq!(kv_format_at(ctx_tokens, 16, true), KvFormat::Full);
        }
        assert_eq!(kv_format_at(0, 0, true), KvFormat::Full);
        assert_eq!(kv_format_at(usize::MAX, 1, true), KvFormat::Full);
    }

    /// The device dequantization of a row matches the host one (the two run the same expression;
    /// the tolerance covers an f32 fused multiply-add contraction).
    #[test]
    fn kv_q4_cube_dequant_matches_host() {
        if konyok_backend::BackendRegistry::require("cpu").is_err() {
            return;
        }
        let device = konyok_backend::open(&"cpu".parse().unwrap()).unwrap();
        let row = data(64, 7);
        let row_len = row.len();
        let (packed, scale, min) = quant_q4(&row);
        let want = dequant_q4(&packed, row_len, scale, min);
        let bytes: Vec<i32> = packed.iter().map(|&byte| i32::from(byte)).collect();
        let byte_count = bytes.len();
        let packed_tensor =
            Tensor::<1, Int>::from_data(TensorData::new(bytes, [byte_count]), &device)
                .try_into_primitive::<CubeBackend>()
                .unwrap();
        let out =
            Tensor::<1>::zeros([row_len], &device).try_into_primitive::<CubeBackend>().unwrap();
        kernel::q4_dequant_row_kernel::launch(
            &packed_tensor.client.clone(),
            konyok_backend::cube_count(1),
            konyok_backend::cubecl::CubeDim::new_1d(row_len as u32),
            packed_tensor.clone().into_tensor_arg(),
            out.clone().into_tensor_arg(),
            scale,
            min,
            row_len,
        );
        let got = konyok_kernel::read_f32(out).unwrap();
        assert_eq!(got.len(), row_len);
        for (index, (&value, &expected)) in got.iter().zip(&want).enumerate() {
            assert!(
                (f64::from(value) - f64::from(expected)).abs() <= 2e-6,
                "element {index}: kernel {value} vs host {expected}"
            );
        }
    }
}