// SPDX-License-Identifier: Apache-2.0

//! M4-S8g accept test (konyok-m4 §3.1 S8, plans §3.4): `gemm_into` writes, into an output passed
//! in (pre-filled with NaN), the bits of `gemm`, for several launch shapes, on every device of the
//! build with the int8 MMA (CUDA sm_80+). Fails on the stub (`Err` not_yet). Run on a CUDA host:
//! `cargo test -p konyok-quant --lib --features cuda -- s8_g` (ignored without the `cuda` feature).
//! Do not edit (O-owned).

use super::*;
use crate::cube::q8f::quantize;
use crate::cube::{plane32, to_cube, to_cube_f, upload_words};
use burn::tensor::{Tensor as BTensor, TensorData};
use burn_cubecl::kernel::into_contiguous;

fn devices() -> Vec<burn::tensor::Device> {
    #[cfg(feature = "cuda")]
    let _ = konyok_core::link_plugins!(konyok_backend_cuda);
    let mut sel = vec!["cpu", "metal:0", "vulkan:0"];
    if cfg!(feature = "cuda") {
        sel.push("cuda:0");
    }
    sel.iter()
        .filter_map(|s| konyok_backend::open(&s.parse().ok()?).ok())
        .collect()
}

fn data(n: usize, seed: usize) -> Vec<f32> {
    (0..n)
        .map(|i| (((i + 13 * seed) * 7919 % 1013) as f32) / 300.0 - 1.7)
        .collect()
}

fn words(t: &CubeTensor, n: usize) -> Vec<u32> {
    let b = t.client.read_one(t.handle.clone()).unwrap();
    bytemuck::cast_slice::<u8, u32>(&b)[..n].to_vec()
}

#[test]
#[cfg_attr(
    not(feature = "cuda"),
    ignore = "CUDA only (int8 MMA, sm_80+): --features cuda on the Linux CUDA box"
)]
fn s8_g_mmq_gemm() {
    let mut ran = 0;
    for dev in devices() {
        for &(rows, k, tokens) in &[
            (128usize, 256usize, 64usize),
            (77, 512, 130),
            (264, 2048, 9),
        ] {
            let x = BTensor::<2>::from_data(
                TensorData::new(data(tokens * k, tokens), [tokens, k]),
                &dev,
            );
            let x = into_contiguous(to_cube_f(x, "x").unwrap());
            if !plane32(&x.client) || !int8_mma(&x.client) {
                break;
            }
            let rb = k / 128 * 34;
            let mut bytes: Vec<u8> = (0..rows * rb)
                .map(|i| ((i * 2_654_435_761usize) >> 13) as u8)
                .collect();
            for (i, blk) in bytes.as_chunks_mut::<34>().0.iter_mut().enumerate() {
                blk[..2].copy_from_slice(
                    &half::f16::from_f32(0.01 + 0.0003 * (i % 97) as f32).to_le_bytes(),
                );
            }
            let w = into_contiguous(to_cube(upload_words(&bytes, &dev), "w").unwrap());
            let qx = quantize(&x, tokens, k).unwrap();
            for shape in [
                None,
                Some(MmqShape {
                    mt: 1,
                    nt: 1,
                    wr: 1,
                    wt: 1,
                }),
                Some(MmqShape {
                    mt: 4,
                    nt: 4,
                    wr: 2,
                    wt: 2,
                }),
            ] {
                with_shape(shape, || {
                    let want = gemm(&w, &qx, rows, rb).unwrap();
                    let o = BTensor::<2>::from_data(
                        TensorData::new(vec![f32::NAN; tokens * rows], [tokens, rows]),
                        &dev,
                    );
                    let o = into_contiguous(to_cube_f(o, "nan").unwrap());
                    gemm_into([&w, &qx.xq, &qx.xd], [&o], [rows, k, tokens, rb]).unwrap();
                    let n = tokens * rows;
                    assert!(
                        words(&o, n) == words(&want, n),
                        "{dev:?} {rows}x{k} t{tokens} {shape:?}: _into differs from gemm"
                    );
                });
                ran += 1;
            }
        }
    }
    assert!(
        ran > 0,
        "no device with the int8 MMA: run with --features cuda on an sm_80+ CUDA host"
    );
}
