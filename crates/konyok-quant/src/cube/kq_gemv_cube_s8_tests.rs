// SPDX-License-Identifier: Apache-2.0

//! M4-S8m accept test (konyok-m4 §3.1 S8): `gemv_kq_cube_into` writes, into an output passed in
//! (pre-filled with NaN), the bits `gemv` returns with the shape forced by [`with_cfg`], for the
//! four formats, on every cube device of the build that runs the kernels (a fixed plane width of
//! at least 8 with plane ops). cube-cpu does not: there the test checks nothing (not a proof). It
//! fails on the stub (`not implemented yet: M4-S8m`). Run: `cargo test -p konyok-quant --lib
//! --features konyok-backend/metal -- s8_m` (Apple M-series) or, on the Linux CUDA box, with the CUDA image, `--gpu` and
//! `--features cuda`. Do not edit (O-owned).

use super::*;
use burn::tensor::{Int, Tensor};
use burn_cubecl::CubeBackend;
use burn_cubecl::kernel::into_contiguous;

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
fn s8_m_gemv_kq_cube() {
    for (spec, dev) in devices() {
        let mut rng = Rng(11);
        let mut checked = 0;
        for fmt in [GemvFmt::Q8_0, GemvFmt::Q4K, GemvFmt::Q5K, GemvFmt::Q6K] {
            for &(rows, k, tokens) in &[(96usize, 1024usize, 1usize), (37, 512, 3)] {
                let bytes = random_weight(&mut rng, fmt, rows, k);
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
                let Some(pdim) = plane_width(&client).filter(|&p| plane_ops && p >= 8) else {
                    continue;
                };
                let cfg = GemvCfg::hand(fmt);
                if !cfg.valid(fmt, pdim, max_units(&client)) {
                    continue;
                }
                let want = with_cfg(Some(cfg), || gemv(fmt, &w, &x, rows, k, tokens)).unwrap();
                let nan = vec![f32::NAN; tokens * rows];
                let out = konyok_kernel::upload_f32(&dev, nan, tokens, rows).unwrap();
                let out = into_contiguous(out);
                gemv_kq_cube_into([&w, &x], [&out], fmt, [rows, k, tokens], cfg).unwrap();
                assert!(
                    bits(out) == bits(want),
                    "{spec} {fmt:?} {cfg} {rows}x{k} t{tokens}: _into differs from gemv"
                );
                checked += 1;
            }
        }
        eprintln!("{spec}: {checked} kq cube GEMVs checked");
    }
}
