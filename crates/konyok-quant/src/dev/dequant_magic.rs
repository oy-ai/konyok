// SPDX-License-Identifier: Apache-2.0

//! Magic-number dequantization of 4-bit weights: OR the nibble into the mantissa of a power of
//! two (`2^23` for `f32`, `1024` / `128` for the packed `f16` / bf16 pair halves) and subtract
//! the base. Bit-identical to `f32::cast_from(nibble)` for all 16 nibbles.

use cubecl::prelude::*;
use konyok_backend::cubecl;

use crate::cube::kernels::f16_bits_to_f32;
use crate::sk::{RAW, bb_of, dc16, ld16, qk_of};

/// `2^23` as `f32` bits: the mantissa base of the `f32` magic dequant.
#[cfg_attr(not(test), allow(dead_code))]
pub const MAGIC_F32: u32 = 0x4B00_0000;
/// `2^23` as `f32`: the value one subtraction removes.
#[cfg_attr(not(test), allow(dead_code))]
pub const MAGIC_F32_BASE: f32 = 8_388_608.0;
/// `1024.0` as `f16` bits: the mantissa base of the `f16` pair magic dequant.
#[cfg_attr(not(test), allow(dead_code))]
pub const MAGIC_F16: u16 = 0x6400;
/// `1024.0` as `f32`: the value removed after widening the `f16` magic halves.
#[cfg_attr(not(test), allow(dead_code))]
pub const MAGIC_F16_BASE: f32 = 1024.0;
/// `128.0` as bf16 bits: the mantissa base of the bf16 pair magic dequant.
#[cfg_attr(not(test), allow(dead_code))]
pub const MAGIC_BF16: u16 = 0x4300;

/// The nibble at `shift` of `word` minus `zero_point`, in one subtraction. Bit-identical to
/// `f32::cast_from(nibble) - zero_point` while `2^23 + zero_point` stays below `2^24`.
#[cube]
#[cfg_attr(not(test), allow(dead_code))]
pub fn dequant_magic_f32_zero_point(word: u32, shift: u32, zero_point: f32) -> f32 {
    let nibble = (word >> shift) & 0xF;
    f32::reinterpret(MAGIC_F32 | nibble) - (MAGIC_F32_BASE + zero_point)
}

/// The nibble at `shift` of `word` as `f32`, exactly `f32::cast_from(nibble)`.
#[cube]
#[cfg_attr(not(test), allow(dead_code))]
pub fn dequant_magic_f32(word: u32, shift: u32) -> f32 {
    dequant_magic_f32_zero_point(word, shift, 0.0)
}

/// Two nibbles of `word` (`shift`, `shift + 4`) OR-ed into base `base`, packed as one 32-bit pair.
#[cube]
#[cfg_attr(not(test), allow(dead_code))]
fn magic_pair(base: u16, word: u32, shift: u32) -> u32 {
    let low = base | u16::cast_from((word >> shift) & 0xF);
    let high = base | u16::cast_from((word >> (shift + 4)) & 0xF);
    (u32::cast_from(high) << 16) | u32::cast_from(low)
}

/// The nibble pair of `word` as `f16` bits (base `1024`).
#[cube]
#[cfg_attr(not(test), allow(dead_code))]
pub fn dequant_magic_f16_pair(word: u32, shift: u32) -> u32 {
    magic_pair(MAGIC_F16, word, shift)
}

/// The nibble pair of `word` as bf16 bits (base `128`).
#[cube]
#[cfg_attr(not(test), allow(dead_code))]
pub fn dequant_magic_bf16_pair(word: u32, shift: u32) -> u32 {
    magic_pair(MAGIC_BF16, word, shift)
}

/// Byte `index` of `word`.
#[cube]
#[cfg_attr(not(test), allow(dead_code))]
fn byte_at(word: u32, index: u32) -> u32 {
    (word >> (8 * index)) & 0xFF
}

/// Tests: all 256 byte values x both nibbles — `out` the magic decode, `out_ref` the scalar cast.
#[cube(launch)]
#[cfg_attr(not(test), allow(dead_code))]
fn dequant_magic_q4_probe(out: &mut Tensor<f32>, out_ref: &mut Tensor<f32>, count: u32) {
    let unit = ABSOLUTE_POS;
    if unit < count as usize {
        let byte_value = (unit / 2) as u32;
        let shift = (unit % 2) as u32 * 4;
        out[unit] = dequant_magic_f32(byte_value, shift);
        out_ref[unit] = f32::cast_from((byte_value >> shift) & 0xF);
    }
}

/// Tests: all 16 nibbles x 16 zero points: the magic subtraction against the scalar one.
#[cube(launch)]
#[cfg_attr(not(test), allow(dead_code))]
fn dequant_magic_zero_probe(out: &mut Tensor<f32>, out_ref: &mut Tensor<f32>, count: u32) {
    let unit = ABSOLUTE_POS;
    if unit < count as usize {
        let nibble = (unit % 16) as u32;
        let zero_point = (unit / 16) as f32;
        out[unit] = dequant_magic_f32_zero_point(nibble, 0, zero_point);
        out_ref[unit] = f32::cast_from(nibble) - zero_point;
    }
}

/// Tests: each byte's `f16` pair against the scalar cast of its two nibbles.
#[cube(launch)]
#[cfg_attr(not(test), allow(dead_code))]
fn dequant_magic_f16_probe(out: &mut Tensor<f32>, out_ref: &mut Tensor<f32>, count: u32) {
    let unit = ABSOLUTE_POS;
    if unit < count as usize {
        let word = unit as u32;
        let pair = dequant_magic_f16_pair(word, 0);
        let low =
            f32::cast_from(half::f16::reinterpret(u16::cast_from(pair & 0xFFFF))) - MAGIC_F16_BASE;
        let high =
            f32::cast_from(half::f16::reinterpret(u16::cast_from(pair >> 16))) - MAGIC_F16_BASE;
        out[2 * unit] = low;
        out[2 * unit + 1] = high;
        out_ref[2 * unit] = f32::cast_from(word & 0xF);
        out_ref[2 * unit + 1] = f32::cast_from((word >> 4) & 0xF);
    }
}

/// Tests: one unit of a Q4_K block: magic decode against `sk::ld16` + `sk::dc16`.
#[cube(launch)]
#[cfg_attr(not(test), allow(dead_code))]
fn dequant_magic_q4k_probe(
    weights: &Tensor<i32>,
    table: &Tensor<i32>,
    out: &mut Tensor<f32>,
    out_ref: &mut Tensor<f32>,
    count: u32,
    #[comptime] format: u32,
    #[comptime] group: u32,
) {
    let unit = ABSOLUTE_POS;
    if unit < count as usize {
        let units_per_block = comptime![qk_of(format, group) / 16];
        let block_bytes = comptime![bb_of(format, group)];
        let value_base = (unit % units_per_block) * 16;
        let block_byte = (unit / units_per_block) * block_bytes;
        let mut raw = Array::<u32>::new(RAW);
        let mut magic_values = Array::<f32>::new(16usize);
        let mut ref_values = Array::<f32>::new(16usize);
        ld16(
            weights, table, block_byte, value_base, &mut raw, 0, format, group,
        );
        dc16(&raw, table, 0, value_base, &mut ref_values, format, group);
        let head = raw[0];
        let base_scale = f16_bits_to_f32(head & 0xFFFF);
        let base_min = f16_bits_to_f32(head >> 16);
        let group_index = (value_base / 32) as u32;
        let slot = group_index % 4;
        let mut scale = byte_at(raw[1], slot) & 63;
        let mut mins = byte_at(raw[2], slot) & 63;
        if group_index >= 4 {
            let packed = byte_at(raw[3], slot);
            scale = (packed & 0xF) | ((byte_at(raw[1], slot) >> 6) << 4);
            mins = (packed >> 4) | ((byte_at(raw[2], slot) >> 6) << 4);
        }
        let scale_gain = base_scale * f32::cast_from(scale);
        let min_offset = base_min * f32::cast_from(mins);
        let nibble_shift = ((value_base / 32) % 2) * 4;
        #[unroll]
        for word_index in 0..4usize {
            let word = raw[4 + word_index];
            #[unroll]
            for byte_index in 0..4u32 {
                let magic = dequant_magic_f32(word, 8 * byte_index + nibble_shift as u32);
                magic_values[4 * word_index + byte_index as usize] =
                    scale_gain * magic - min_offset;
            }
        }
        #[unroll]
        for value_index in 0..16usize {
            out[16 * unit + value_index] = magic_values[value_index];
            out_ref[16 * unit + value_index] = ref_values[value_index];
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sk::F_Q4_K;
    use burn::tensor::{Device, Tensor, TensorData};
    use konyok_backend::burn_cubecl::{CubeBackend, tensor::CubeTensor};

    /// The cube-cpu device with its refined caps, or `None` when the runtime is not in this build.
    fn cube_device() -> Option<(Device, konyok_backend::BackendCaps)> {
        let Ok(spec) = "cpu".parse::<konyok_backend::DeviceSpec>() else {
            return None;
        };
        konyok_backend::open_with_caps(&spec)
            .inspect_err(|err| eprintln!("cube-cpu runtime not available: {err}"))
            .ok()
    }

    /// `bytes` as packed little-endian words (+ 2 guard words) on `device`.
    fn words_on(bytes: &[u8], device: &Device) -> Option<CubeTensor> {
        let tensor = crate::cube::upload_words(bytes, device);
        tensor.try_into_primitive::<CubeBackend>().ok()
    }

    /// `count` NaN floats as a `[1, count]` tensor (an unwritten slot stays recognizable).
    fn floats_on(count: usize, device: &Device) -> Option<CubeTensor> {
        let tensor =
            Tensor::<2>::from_data(TensorData::new(vec![f32::NAN; count], [1, count]), device);
        tensor.try_into_primitive::<CubeBackend>().ok()
    }

    /// Two `[1, count]` NaN tensors, or `None` if the runtime rejects them.
    fn float_pair(count: usize, device: &Device) -> Option<(CubeTensor, CubeTensor)> {
        let out = floats_on(count, device)?;
        Some((out, floats_on(count, device)?))
    }

    /// Two NaN `[1, count]` outputs on `device`; `label` names the caller in the failure message.
    fn nan_pair(label: &str, count: usize, device: &Device) -> Option<(CubeTensor, CubeTensor)> {
        let Some(pair) = float_pair(count, device) else {
            eprintln!("{label}: output allocation failed");
            return None;
        };
        Some(pair)
    }

    /// Two NaN outputs of `checked` values each, one unchecked probe launch over `count` units,
    /// and a bit-equality assert over the two outputs.
    macro_rules! launch_pair_probe {
        ($probe:ident, $count:expr, $checked:expr, $device:expr, $label:expr) => {{
            let Some((out, out_ref)) = nan_pair($label, $checked, $device) else {
                return;
            };
            let client = out.client.clone();
            let cubes = $count.div_ceil(32) as u32;
            $probe::launch(
                &client,
                CubeCount::Static(cubes, 1, 1),
                CubeDim::new_1d(32),
                out.clone().into_tensor_arg(),
                out_ref.clone().into_tensor_arg(),
                $count as u32,
            );
            assert_bits_equal(&out, &out_ref, $checked);
        }};
    }

    /// The `f32` words of a tensor's device memory.
    fn read_f32(tensor: &CubeTensor) -> Vec<f32> {
        match tensor.client.read_one(tensor.handle.clone()) {
            Ok(bytes) => bytemuck::cast_slice::<u8, f32>(&bytes).to_vec(),
            Err(_) => Vec::new(),
        }
    }

    /// Asserts `out` and `out_ref` hold the same `count` bit patterns, in order.
    fn assert_bits_equal(out: &CubeTensor, out_ref: &CubeTensor, count: usize) {
        let got = read_f32(out);
        let want = read_f32(out_ref);
        assert_eq!((got.len(), want.len()), (count, count));
        for index in 0..count {
            assert_eq!(got[index].to_bits(), want[index].to_bits(), "index {index}");
        }
    }

    /// The `f16` bits of `value`.
    fn f16_bits(value: f32) -> u16 {
        half::f16::from_f32(value).to_bits()
    }

    /// One Q4_K block: super scale / min bits, 12 scale bytes, and the fill byte.
    fn q4k_block(base_bits: u16, min_bits: u16, scales: [u8; 12], byte_value: u8) -> Vec<u8> {
        let quantized_bytes = qk_of(F_Q4_K, 0) / 2;
        let mut block = Vec::with_capacity(bb_of(F_Q4_K, 0));
        block.extend_from_slice(&base_bits.to_le_bytes());
        block.extend_from_slice(&min_bits.to_le_bytes());
        block.extend_from_slice(&scales);
        block.extend(std::iter::repeat_n(byte_value, quantized_bytes));
        block
    }

    #[test]
    fn dequant_magic_q4_all_bytes() {
        let Some((device, _)) = cube_device() else {
            return;
        };
        launch_pair_probe!(
            dequant_magic_q4_probe,
            512usize,
            512,
            &device,
            "dequant_magic_q4_all_bytes"
        );
    }

    #[test]
    fn dequant_magic_zero_point() {
        let Some((device, _)) = cube_device() else {
            return;
        };
        launch_pair_probe!(
            dequant_magic_zero_probe,
            256usize,
            256,
            &device,
            "dequant_magic_zero_point"
        );
    }

    #[test]
    fn dequant_magic_f16_pairs() {
        let Some((device, caps)) = cube_device() else {
            return;
        };
        let Some(device_caps) = konyok_backend::devcaps::of_device(&device, &caps) else {
            eprintln!("dequant_magic_f16_pairs: the device reports no CubeCL caps");
            return;
        };
        if !device_caps.f16 {
            eprintln!("dequant_magic_f16_pairs: skipping, the device has no f16");
            return;
        }
        launch_pair_probe!(
            dequant_magic_f16_probe,
            256usize,
            512,
            &device,
            "dequant_magic_f16_pairs"
        );
    }

    #[test]
    fn dequant_magic_q4k_block_matches() {
        let Some((device, _)) = cube_device() else {
            return;
        };
        let bases = [f16_bits(1.0), f16_bits(-0.25), f16_bits(0.0625)];
        let mins = [f16_bits(0.0), f16_bits(0.125), f16_bits(-0.03125)];
        let scale_sets = [
            [1, 2, 3, 4, 5, 6, 7, 8, 0xFF, 0xFF, 0xFF, 0xFF],
            [
                0x3F, 0x2A, 0x15, 0x08, 0x31, 0x22, 0x13, 0x04, 0x96, 0x5A, 0x2D, 0x17,
            ],
            [
                0xC1, 0xC2, 0xC3, 0xC4, 0xC5, 0xC6, 0xC7, 0xC8, 0xFF, 0xFF, 0xFF, 0xFF,
            ],
        ];
        let mut bytes = Vec::new();
        for ((base, min), scales) in bases.into_iter().zip(mins).zip(scale_sets) {
            for byte_value in 0..=u8::MAX {
                bytes.extend(q4k_block(base, min, scales, byte_value));
            }
        }
        let units = bytes.len() / bb_of(F_Q4_K, 0) * (qk_of(F_Q4_K, 0) / 16);
        let Some(weights) = words_on(&bytes, &device) else {
            eprintln!("dequant_magic_q4k_block_matches: weight upload failed");
            return;
        };
        let tab_bytes: Vec<u8> = crate::sk::tab_of(F_Q4_K)
            .iter()
            .flat_map(|value| value.to_le_bytes())
            .collect();
        let Some(table) = words_on(&tab_bytes, &device) else {
            eprintln!("dequant_magic_q4k_block_matches: table upload failed");
            return;
        };
        let Some((out, out_ref)) = nan_pair("dequant_magic_q4k_block_matches", 16 * units, &device)
        else {
            return;
        };
        let client = out.client.clone();
        let cubes = units.div_ceil(32) as u32;
        dequant_magic_q4k_probe::launch(
            &client,
            CubeCount::Static(cubes, 1, 1),
            CubeDim::new_1d(32),
            weights.into_tensor_arg(),
            table.into_tensor_arg(),
            out.clone().into_tensor_arg(),
            out_ref.clone().into_tensor_arg(),
            units as u32,
            F_Q4_K,
            0,
        );
        assert_bits_equal(&out, &out_ref, 16 * units);
    }
}
