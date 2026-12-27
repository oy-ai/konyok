// SPDX-License-Identifier: Apache-2.0

//! M4-S8k, M4-S8l accept tests (konyok-m4 §3.1 S8): each `<name>_into` writes, into outputs passed
//! in (pre-filled with NaN), the bits its wrapper (`gemv` / `gemm` with the launch shape forced by
//! [`with_shapes`]) returns, on every cube device of the build that runs the kernel (plane ops;
//! cmma for the GEMM). cube-cpu runs neither: there the tests check nothing (not a proof). They
//! fail on the stubs (`not implemented yet: M4-S8x`). Run: `cargo test -p konyok-quant --lib
//! --features konyok-backend/metal -- s8_` (Apple M-series, Metal) or, on Linux x86_64 + CUDA,
//! with the CUDA image, `--gpu` and `--features cuda`. Do not edit (O-owned).

use super::*;
use crate::QuantRegistry;
use burn::tensor::{Int, Tensor, TensorData};
use burn_cubecl::CubeBackend;
use burn_cubecl::kernel::into_contiguous;

fn devices() -> Vec<(String, burn::tensor::Device)> {
    let _ = konyok_core::link_plugins!(konyok_backend_cuda);
    konyok_kernel::devices()
}

fn up_words(bytes: &[u8], dev: &burn::tensor::Device) -> CubeTensor {
    let t: Tensor<1, Int> = super::super::upload_words(bytes, dev);
    t.try_into_primitive::<CubeBackend>().unwrap()
}

fn up_x(v: Vec<f32>, tokens: usize, k: usize, dev: &burn::tensor::Device) -> CubeTensor {
    Tensor::<2>::from_data(TensorData::new(v, [tokens, k]), dev)
        .try_into_primitive::<CubeBackend>()
        .unwrap()
}

/// A NaN-filled output, contiguous as every kernel output is: `from_data` pads the rows on CUDA.
fn nan(n0: usize, n1: usize, dev: &burn::tensor::Device) -> CubeTensor {
    into_contiguous(up_x(vec![f32::NAN; n0 * n1], n0, n1, dev))
}

fn bits(t: CubeTensor) -> Vec<u32> {
    konyok_kernel::read_f32(t)
        .unwrap()
        .into_iter()
        .map(f32::to_bits)
        .collect()
}

/// Random Q2_0 weight bytes (`rows × k`, group 64, 18-byte blocks: an f16 scale in 0.01..0.05,
/// random codes), the row bytes and the group.
fn q2_0(rows: usize, k: usize, seed: u32) -> (Vec<u8>, usize, u32) {
    let fmt = QuantRegistry::get("q2_0").unwrap();
    let (be, bb) = (fmt.block_elems(), fmt.block_bytes());
    let group = super::super::CubeCodec::of(fmt).unwrap().group;
    let mut s = u64::from(seed);
    let mut next = move || {
        s = s
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (s >> 33) as u32
    };
    let mut w: Vec<u8> = (0..rows * k / be * bb).map(|_| next() as u8).collect();
    for blk in w.chunks_exact_mut(bb) {
        let d = half::f16::from_f32(0.01 + 0.04 * ((next() % 1000) as f32 / 1000.0));
        blk[..2].copy_from_slice(&d.to_le_bytes());
    }
    (w, k / be * bb, group)
}

fn xs(n: usize, seed: usize) -> Vec<f32> {
    (0..n)
        .map(|i| (((i + 13 * seed) * 7919 % 1013) as f32) / 300.0 - 1.7)
        .collect()
}

#[test]
fn s8_k_uni_gemv() {
    for (spec, dev) in devices() {
        for &(rows, k, tokens) in &[(7usize, 256usize, 1usize), (33, 640, 2), (130, 2048, 8)] {
            let (wb, rb, group) = q2_0(rows, k, 5);
            let (w, x) = (
                up_words(&wb, &dev),
                up_x(xs(tokens * k, 1), tokens, k, &dev),
            );
            if !gemv_ok(&x.client, k, group) {
                eprintln!("{spec}: no plane ops, universal GEMV not checked");
                break;
            }
            for shape in [
                GemvShape::DEFAULT,
                GemvShape {
                    units: 64,
                    rpc: 2,
                    depth: 1,
                },
            ] {
                if shape.rpc * tokens > 32 {
                    continue;
                }
                let want = with_shapes(Some(shape), None, || {
                    gemv(&w, &x, rows, k, tokens, rb, group)
                })
                .unwrap();
                let out = nan(tokens, rows, &dev);
                uni_gemv_into([&w, &x], [&out], [rows, k, tokens, rb], group, shape).unwrap();
                assert!(
                    bits(out) == bits(want),
                    "{spec} {shape} {rows}x{k} t{tokens}: _into differs from gemv"
                );
            }
        }
    }
}

#[test]
fn s8_l_cmma_gemm() {
    for (spec, dev) in devices() {
        for &(rows, k, tokens) in &[(64usize, 256usize, 9usize), (128, 1024, 70)] {
            let (wb, rb, group) = q2_0(rows, k, 7);
            let (w, x) = (
                up_words(&wb, &dev),
                up_x(xs(tokens * k, 2), tokens, k, &dev),
            );
            let Some(mma) =
                with_selected(UniSelect::All, || gemm_wanted(&x.client, rows, k, group))
            else {
                eprintln!("{spec}: no plane ops / half cmma, universal GEMM not checked");
                break;
            };
            let shape = GemmShape::default_for(&x.client);
            let want = with_shapes(None, Some(shape), || {
                gemm(mma, &w, &x, rows, k, tokens, rb, group)
            })
            .unwrap();
            let padded = nan(tokens.div_ceil(shape.t) * shape.t, rows, &dev);
            cmma_gemm_into(
                [&w, &x],
                [&padded],
                mma,
                [rows, k, tokens, rb],
                group,
                shape,
            )
            .unwrap();
            let got = bits(padded);
            assert!(
                got[..tokens * rows] == bits(want)[..],
                "{spec} {shape} {rows}x{k} t{tokens}: _into differs from gemm"
            );
        }
    }
}
