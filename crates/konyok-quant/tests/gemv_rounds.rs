// SPDX-License-Identifier: Apache-2.0

//! The GEMV that reads its weight once for all rows (`konyok_quant::sk::gemv_rounds`): an output row
//! has the bits of its own one-row launch in a call of any width, and the values of the f64 dot. On
//! every CubeCL device with planes of 32 lanes; the CPU runtime has none.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

konyok_backend::with_cube! {
    #[path = "sk_common/mod.rs"]
    mod sk_common;

    use burn::tensor::Device;
    use konyok_quant::sk::gemv::SkArgs;
    use konyok_quant::sk::gemv_rounds::gemv_rounds_into;
    use konyok_quant::sk::{self, qk_of};
    use sk_common::*;

    /// The devices whose planes hold the 32 lanes the kernel is written for.
    fn wide_plane_devices() -> Vec<(String, Device)> {
        link();
        let _ = konyok_core::link_plugins!(konyok_backend_cuda);
        let devices = konyok_kernel::devices();
        assert!(!devices.is_empty(), "no cube device opens in this build");
        devices.into_iter().filter(|(name, _)| name != "cpu").collect()
    }

    /// Weight rows, blocks per row.
    const SHAPES: [(usize, usize); 3] = [(1, 1), (5, 9), (130, 3)];
    const TOKENS: [usize; 9] = [1, 2, 7, 8, 9, 16, 24, 31, 32];

    fn check(device: &Device, on: &str, fmt: u32, group: u32) {
        for (rows, blocks) in SHAPES {
            let columns = blocks * qk_of(fmt, group);
            let weight = seeded_blocks(fmt, group, rows * blocks, 0x0A11 ^ u64::from(fmt) ^ ((rows as u64) << 8));
            let decoded = decode(fmt, group, &weight);
            let (weight, table) = (words(&weight, device), ints(sk::tab_of(fmt), device));
            let input = acts(32 * columns, 77 + rows as u64);
            let run = |first: usize, tokens: usize| {
                let x = floats(input[first * columns..(first + tokens) * columns].to_vec(), tokens, columns, device);
                let out = floats(vec![f32::NAN; tokens * rows], tokens, rows, device);
                let args = SkArgs { fmt, group, rows: rows as u32, cols: columns as u32, t: tokens as u32 };
                gemv_rounds_into(&args, &weight, &table, &x, &out).unwrap();
                host(&out)
            };
            let alone: Vec<f32> = (0..32).flat_map(|token| run(token, 1)).collect();
            let what = format!("{on} {} {rows}x{columns}", case_name(fmt, group));
            for tokens in TOKENS {
                let got = run(0, tokens);
                for (at, (got, want)) in got.iter().zip(&alone).enumerate() {
                    assert_eq!(got.to_bits(), want.to_bits(), "{what}: value {at} of {tokens} rows: {got} vs {want}");
                }
            }
            for (at, got) in alone.iter().enumerate() {
                let (token, row) = (at / rows, at % rows);
                let products = decoded[row * columns..(row + 1) * columns]
                    .iter()
                    .zip(&input[token * columns..(token + 1) * columns])
                    .map(|(w, x)| f64::from(*w) * f64::from(*x));
                let (want, scale) = products.fold((0.0, 1e-30), |(sum, size), p| (sum + p, size + p.abs()));
                assert!((f64::from(*got) - want).abs() <= 1e-4 * scale, "{what} [{token}, {row}]: {got} vs {want}");
            }
        }
    }

    #[test]
    fn eight_bit_rows_keep_their_bits_in_every_call() {
        for (name, device) in &wide_plane_devices() {
            check(device, name, sk::F_Q8_0, 0);
        }
    }

    #[test]
    fn rows_of_every_format_keep_their_bits_in_every_call() {
        for (name, device) in &wide_plane_devices() {
            for (fmt, group) in cases() {
                check(device, name, fmt, group);
            }
        }
    }
}
