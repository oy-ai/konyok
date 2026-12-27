// SPDX-License-Identifier: Apache-2.0

//! M4-S8d, e accept tests (konyok-m4 §3.1 S8, plans §3.4): `quantize_into` / `gemv_into` of
//! `q8f.rs` write, into outputs passed in (pre-filled with NaN), the bits of their wrappers
//! (`quantize`, `gemv`), on every device of the build with 32-lane planes (CUDA). They fail on the
//! stubs (`Err` not_yet). Run on a CUDA host: `cargo test -p konyok-quant --lib --features cuda --
//! s8_` (ignored without the `cuda` feature). Do not edit (O-owned).

use super::*;
use crate::cube::{plane32, to_cube, to_cube_f, upload_words};
use burn::tensor::{Int, Tensor as BTensor, TensorData};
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

/// `rows` rows of 2-bit affine blocks of `group` values (`2 + group/4` bytes: an f16 scale, the
/// codes): the uploaded words and the row bytes.
fn weight(
    rows: usize,
    k: usize,
    group: usize,
    seed: u32,
    dev: &burn::tensor::Device,
) -> (CubeTensor, usize) {
    let bb = 2 + group / 4;
    let rb = k / group * bb;
    let mut s = seed;
    let mut bytes: Vec<u8> = (0..rows * rb)
        .map(|_| {
            s = s.wrapping_mul(1_103_515_245).wrapping_add(12_345);
            (s >> 16) as u8
        })
        .collect();
    for (i, blk) in bytes.chunks_exact_mut(bb).enumerate() {
        blk[..2]
            .copy_from_slice(&half::f16::from_f32(0.01 + 0.0003 * (i % 97) as f32).to_le_bytes());
    }
    (
        into_contiguous(to_cube(upload_words(&bytes, dev), "w").unwrap()),
        rb,
    )
}

fn act(tokens: usize, k: usize, seed: usize, dev: &burn::tensor::Device) -> CubeTensor {
    let x = BTensor::<2>::from_data(TensorData::new(data(tokens * k, seed), [tokens, k]), dev);
    into_contiguous(to_cube_f(x, "x").unwrap())
}

fn nan(tokens: usize, rows: usize, dev: &burn::tensor::Device) -> CubeTensor {
    let x = BTensor::<2>::from_data(
        TensorData::new(vec![f32::NAN; tokens * rows], [tokens, rows]),
        dev,
    );
    into_contiguous(to_cube_f(x, "nan").unwrap())
}

/// The first `n` words of `t`'s buffer (from its offset).
fn words(t: &CubeTensor, n: usize) -> Vec<u32> {
    let b = t.client.read_one(t.handle.clone()).unwrap();
    bytemuck::cast_slice::<u8, u32>(&b)[..n].to_vec()
}

#[test]
#[cfg_attr(
    not(feature = "cuda"),
    ignore = "CUDA only (32-lane planes): --features cuda on the Linux CUDA box"
)]
fn s8_d_q8f_quantize() {
    let mut ran = 0;
    for dev in devices() {
        for (tokens, k) in [(1usize, 512usize), (3, 2048), (8, 5120)] {
            let x = act(tokens, k, tokens, &dev);
            if !plane32(&x.client) {
                break;
            }
            let n_blocks = tokens * k / 32;
            let qx = quantize(&x, tokens, k).unwrap();
            let want = words(&qx.xq, 10 * n_blocks);
            let fill = vec![f32::NAN.to_bits() as i32; 10 * n_blocks];
            let buf = BTensor::<1, Int>::from_data(TensorData::new(fill, [10 * n_blocks]), &dev);
            let buf = into_contiguous(to_cube(buf, "buf").unwrap());
            let (xq, xd, xs) = konyok_ops::q8::views(&buf, n_blocks);
            quantize_into([&x], [&xq, &xd, &xs], [tokens, k]).unwrap();
            assert!(
                words(&buf, 10 * n_blocks) == want,
                "{dev:?} t{tokens} k{k}: _into differs from quantize"
            );
            ran += 1;
        }
    }
    assert!(
        ran > 0,
        "no device with 32-lane planes: run with --features cuda on a CUDA host"
    );
}

#[test]
#[cfg_attr(
    not(feature = "cuda"),
    ignore = "CUDA only (32-lane planes): --features cuda on the Linux CUDA box"
)]
fn s8_e_q8f_gemv() {
    let mut ran = 0;
    for dev in devices() {
        for &(rows, k, tokens, group) in &[
            (37usize, 1024usize, 1usize, 128usize),
            (300, 2048, 3, 128),
            (77, 512, 2, 64),
        ] {
            let x = act(tokens, k, rows, &dev);
            if !plane32(&x.client) {
                break;
            }
            let (w, rb) = weight(rows, k, group, rows as u32, &dev);
            let qx = quantize(&x, tokens, k).unwrap();
            let shapes = [
                None,
                Some(Q8fShape {
                    rpw: 2,
                    ksplit: 2,
                    depth: 2,
                    wpc: 4,
                    cubes: 0,
                    staged: false,
                }),
                Some(Q8fShape {
                    rpw: 3,
                    ksplit: 2,
                    depth: 3,
                    wpc: 8,
                    cubes: 3,
                    staged: true,
                }),
            ];
            for shape in shapes {
                with_shape(shape, || {
                    let want = gemv(&w, &qx, rows, rb, group as u32).unwrap();
                    let o = nan(tokens, rows, &dev);
                    gemv_into(
                        [&w, &qx.xq, &qx.xd, &qx.xs],
                        [&o],
                        [rows, rb],
                        group as u32,
                        [tokens, k],
                    )
                    .unwrap();
                    let n = tokens * rows;
                    assert!(
                        words(&o, n) == words(&want, n),
                        "{dev:?} {rows}x{k} t{tokens} g{group} {shape:?}: _into differs from gemv"
                    );
                });
                ran += 1;
            }
        }
    }
    assert!(
        ran > 0,
        "no device with 32-lane planes: run with --features cuda on a CUDA host"
    );
}
