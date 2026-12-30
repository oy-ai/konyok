// SPDX-License-Identifier: Apache-2.0

//! M4-S8a..c accept tests (konyok-m4 §3.1 S8, plans §3.4): each `<name>_into` of `plain.rs` writes,
//! into outputs passed in (pre-filled with NaN), the bits its wrapper (`launch_gemv_or_gemm`,
//! `launch_two_f32`) returns, on every cube device of the build. They fail on the stubs (`Err`
//! not_yet). The f64 halves run on the devices whose accumulator is f64, so not on Metal.
//! Run: `cargo test -p konyok-quant --lib --features konyok-backend/cube-cpu -- s8_` (s8_c:
//! `--features cuda` on a CUDA host). Do not edit (O-owned).

use super::*;
use burn::tensor::TensorData;

/// `cpu`, `metal:0`, `vulkan:0` (and `cuda:0` with the `cuda` feature): the ones that open.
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

/// `rows · k` f16 weights as the uploaded words `plain_at` reads.
fn weight(rows: usize, k: usize, seed: usize, dev: &burn::tensor::Device) -> CubeTensor {
    let bytes: Vec<u8> = data(rows * k, seed)
        .iter()
        .flat_map(|v| half::f16::from_f32(*v / 8.0).to_le_bytes())
        .collect();
    into_contiguous(to_cube(upload_words(&bytes, dev), "w").unwrap())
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

fn bits(t: &CubeTensor) -> Vec<u32> {
    let n = t.meta.shape().num_elements();
    let b = t.client.read_one(t.handle.clone()).unwrap();
    bytemuck::cast_slice::<u8, u32>(&b)[..n].to_vec()
}

fn same(what: &str, got: &CubeTensor, want: &CubeTensor) {
    assert!(
        bits(got) == bits(want),
        "{what}: _into differs from the wrapper"
    );
}

#[test]
fn s8_a_plain_gemv() {
    for dev in devices() {
        let (rows1, rows2, k) = (37usize, 11usize, 640usize);
        let (w, w2) = (weight(rows1, k, 1, &dev), weight(rows2, k, 2, &dev));
        for tokens in [1usize, 3] {
            let x = act(tokens, k, 3 + tokens, &dev);
            for round in [false, true] {
                for second in [None, Some(rows2)] {
                    let sw = second.map(|r| (&w2, r));
                    let what = format!("{dev:?} t{tokens} round {round} second {second:?}");
                    let (want, want2) =
                        launch_gemv_or_gemm::<f32>(ELEM_F16, round, &w, sw, &x, rows1, k, tokens)
                            .unwrap();
                    let (o, o2) = (nan(tokens, rows1, &dev), nan(tokens, rows2, &dev));
                    let w2r = if second.is_some() { &w2 } else { &w };
                    let o2r = if second.is_some() { &o2 } else { &o };
                    plain_gemv_into::<f32>(
                        [&w, w2r, &x],
                        [&o, o2r],
                        ELEM_F16,
                        round,
                        second,
                        [rows1, k, tokens],
                    )
                    .unwrap();
                    same(&format!("{what} f32 out"), &o, &want);
                    if let Some(want2) = &want2 {
                        same(&format!("{what} f32 out2"), &o2, want2);
                    }
                    if Accum::best_for(&w.client) != Accum::F64 {
                        continue;
                    }
                    let (want, want2) =
                        launch_gemv_or_gemm::<f64>(ELEM_F16, round, &w, sw, &x, rows1, k, tokens)
                            .unwrap();
                    let (o, o2) = (nan(tokens, rows1, &dev), nan(tokens, rows2, &dev));
                    let o2r = if second.is_some() { &o2 } else { &o };
                    plain_gemv_into::<f64>(
                        [&w, w2r, &x],
                        [&o, o2r],
                        ELEM_F16,
                        round,
                        second,
                        [rows1, k, tokens],
                    )
                    .unwrap();
                    same(&format!("{what} f64 out"), &o, &want);
                    if let Some(want2) = &want2 {
                        same(&format!("{what} f64 out2"), &o2, want2);
                    }
                }
            }
        }
    }
}

#[test]
fn s8_b_plain_gemm() {
    for dev in devices() {
        let (rows, k, tokens) = (33usize, 72usize, 20usize);
        let (w, x) = (weight(rows, k, 4, &dev), act(tokens, k, 5, &dev));
        for mode in ["tiled16", "reg", "exact"] {
            with_gemm(mode, || {
                for round in [false, true] {
                    let what = format!("{dev:?} {mode} round {round}");
                    let want = launch::<f32>(ELEM_F16, round, &w, &x, rows, k, tokens).unwrap();
                    let o = nan(tokens, rows, &dev);
                    plain_gemm_into::<f32>([&w, &x], [&o], ELEM_F16, round, [rows, k, tokens])
                        .unwrap();
                    same(&format!("{what} f32"), &o, &want);
                    if Accum::best_for(&w.client) == Accum::F64 {
                        let want = launch::<f64>(ELEM_F16, round, &w, &x, rows, k, tokens).unwrap();
                        let o = nan(tokens, rows, &dev);
                        plain_gemm_into::<f64>([&w, &x], [&o], ELEM_F16, round, [rows, k, tokens])
                            .unwrap();
                        same(&format!("{what} f64"), &o, &want);
                    }
                }
            });
        }
    }
}

/// CUDA only: `launch_two_f32` runs where `seg_ok` (32-lane planes).
#[test]
#[cfg_attr(
    not(feature = "cuda"),
    ignore = "CUDA only (32-lane planes): --features cuda on the Linux CUDA box"
)]
fn s8_c_plain_two() {
    let mut ran = 0;
    for dev in devices() {
        let (rows, rows2, k) = (48usize, 48usize, 5120usize);
        let (w, w2) = (weight(rows, k, 6, &dev), weight(rows2, k, 7, &dev));
        for tokens in [1usize, 2, 8] {
            let x = act(tokens, k, 8 + tokens, &dev);
            for round in [false, true] {
                let Some((want, want2)) =
                    launch_two_f32(ELEM_F16, round, &w, &w2, &x, rows, rows2, k, tokens).unwrap()
                else {
                    continue;
                };
                let (o, o2) = (nan(tokens, rows, &dev), nan(tokens, rows2, &dev));
                plain_two_into(
                    [&w, &w2, &x],
                    [&o, &o2],
                    ELEM_F16,
                    round,
                    [rows, rows2, k, tokens],
                )
                .unwrap();
                same(&format!("{dev:?} t{tokens} round {round} out"), &o, &want);
                same(
                    &format!("{dev:?} t{tokens} round {round} out2"),
                    &o2,
                    &want2,
                );
                ran += 1;
            }
        }
    }
    assert!(
        ran > 0,
        "no device with 32-lane planes: run with --features cuda on a CUDA host"
    );
}
