// SPDX-License-Identifier: Apache-2.0

//! M4-S8f accept test (konyok-m4 §3.1 S8, plans §3.4): `skinny_into` writes, into an output
//! passed in (pre-filled with NaN), the bits of `launch`, on every device of the build where the
//! skinny GEMM runs (32-lane planes: CUDA). Fails on the stub (`Err` not_yet). Run on a CUDA host:
//! `cargo test -p konyok-quant --lib --features cuda -- s8_f` (ignored without the `cuda` feature).
//! Do not edit (O-owned).

use super::*;
use crate::cube::plain::{ELEM_BF16, ELEM_F16, ELEM_F32};
use crate::cube::{to_cube, to_cube_f, upload_words};
use burn::tensor::{Tensor as BTensor, TensorData};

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
    ignore = "CUDA only (32-lane planes): --features cuda on the Linux CUDA box"
)]
fn s8_f_skinny() {
    let mut ran = 0;
    for dev in devices() {
        for &(rows, k, tokens) in &[
            (48usize, 5120usize, 256usize),
            (37, 512, 9),
            (256, 1024, 33),
        ] {
            for elem in [ELEM_F32, ELEM_F16, ELEM_BF16] {
                let v = data(rows * k, rows + elem as usize);
                let bytes: Vec<u8> = match elem {
                    ELEM_F32 => v.iter().flat_map(|x| x.to_le_bytes()).collect(),
                    ELEM_F16 => v
                        .iter()
                        .flat_map(|x| half::f16::from_f32(*x).to_le_bytes())
                        .collect(),
                    _ => v
                        .iter()
                        .flat_map(|x| half::bf16::from_f32(*x).to_le_bytes())
                        .collect(),
                };
                let w = into_contiguous(to_cube(upload_words(&bytes, &dev), "w").unwrap());
                let x = BTensor::<2>::from_data(
                    TensorData::new(data(tokens * k, tokens), [tokens, k]),
                    &dev,
                );
                let x = into_contiguous(to_cube_f(x, "x").unwrap());
                let Some(want) = launch(elem, &w, &x, rows, k) else {
                    continue;
                };
                let want = want.unwrap();
                let o = BTensor::<2>::from_data(
                    TensorData::new(vec![f32::NAN; tokens * rows], [tokens, rows]),
                    &dev,
                );
                let o = into_contiguous(to_cube_f(o, "nan").unwrap());
                skinny_into([&w, &x], [&o], elem, false, [rows, k]).unwrap();
                let n = tokens * rows;
                assert!(
                    words(&o, n) == words(&want, n),
                    "{dev:?} {rows}x{k} t{tokens} elem {elem}: _into differs from launch"
                );
                ran += 1;
            }
        }
    }
    assert!(
        ran > 0,
        "no device runs the skinny GEMM: run with --features cuda on a CUDA host"
    );
}
