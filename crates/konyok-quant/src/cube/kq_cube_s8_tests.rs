// SPDX-License-Identifier: Apache-2.0

//! M4-S8n accept test (konyok-m4 §3.1 S8): `kq_cube_gemm_into` writes, into a token-padded output
//! passed in (pre-filled with NaN), the bits `gemm` returns with the tile forced by
//! [`with_shape`] (compared on the `[tokens, rows]` prefix), on every cube device of the build
//! with a half cooperative-matrix shape and plane ops. cube-cpu has neither: there the test checks
//! nothing (not a proof). It fails on the stub (`not implemented yet: M4-S8n`). Run: `cargo test
//! -p konyok-quant --lib --features konyok-backend/metal -- s8_n` (Apple M-series) or, on the Linux CUDA box, with the CUDA image,
//! `--gpu` and `--features cuda`. Do not edit (O-owned).

use super::*;
use burn::tensor::{Int, Tensor, TensorData};
use burn_cubecl::CubeBackend;

fn devices() -> Vec<(String, burn::tensor::Device)> {
    let _ = konyok_core::link_plugins!(konyok_backend_cuda);
    konyok_kernel::devices()
}

fn bits(t: CubeTensor) -> Vec<u32> {
    konyok_kernel::read_f32(t)
        .unwrap()
        .into_iter()
        .map(f32::to_bits)
        .collect()
}

#[test]
fn s8_n_kq_cube_gemm() {
    for (spec, dev) in devices() {
        let mut rng = Rng(17);
        for &(rows, k, tokens) in &[(64usize, 512usize, 9usize), (128, 1024, 70)] {
            let bytes = random_q4k(&mut rng, rows, k);
            let w: CubeTensor = Tensor::<1, Int>::try_into_primitive::<CubeBackend>(
                super::super::upload_words(&bytes, &dev),
            )
            .unwrap();
            let xv: Vec<f32> = (0..tokens * k).map(|_| rng.unit()).collect();
            let x = konyok_kernel::upload_f32(&dev, xv, tokens, k).unwrap();
            let client = x.client.clone();
            let plane_ops = client
                .properties()
                .features
                .plane
                .contains(cubecl::features::Plane::Ops);
            let Some(mma) = mma_for(&client, rows, k).filter(|_| plane_ops) else {
                eprintln!("{spec}: no half cmma / plane ops, Q4_K cube GEMM not checked");
                break;
            };
            let shape = GemmShape::default_for(&client);
            let want = with_shape(Some(shape), || gemm(mma, &w, &x, rows, k, tokens)).unwrap();
            let t = tokens.div_ceil(shape.t) * shape.t;
            let nan = vec![f32::NAN; t * rows];
            let padded = Tensor::<2>::from_data(TensorData::new(nan, [t, rows]), &dev)
                .try_into_primitive::<CubeBackend>()
                .unwrap();
            kq_cube_gemm_into([&w, &x], [&padded], mma, [rows, k, tokens], shape).unwrap();
            let got = bits(padded);
            assert!(
                got[..tokens * rows] == bits(want)[..],
                "{spec} {shape} {rows}x{k} t{tokens}: _into differs from gemm"
            );
        }
    }
}
