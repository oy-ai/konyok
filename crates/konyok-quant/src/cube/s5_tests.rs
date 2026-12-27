// SPDX-License-Identifier: Apache-2.0

//! M4-S5a..l accept tests (konyok-m4 §3.1 S5 = `q:mod.rs`): each `<name>_into` writes, into
//! outputs passed in (pre-filled with NaN), the bits its wrapper (`launch`, `launch_tok`,
//! `launch_multi`, `q8_multi`, `CubeQMatmul::matmul_many_plain`)
//! returns, on every cube device of the build where that branch runs (elsewhere a test returns
//! early: a cube-cpu run is no proof for the 32-lane-plane / Metal / tensor-core rows, see each
//! stub's `Runs on:`). They fail on the stubs (`not_yet`). Run: `cargo test -p konyok-quant --lib
//! --features konyok-backend/cube-cpu -- s5_` (Metal rows: `--features konyok-backend/metal`; CUDA rows:
//! `--features cuda`). Do not edit (O-owned).

use super::*;
use burn::tensor::TensorData;
use konyok_core::SharedBytes;

/// Every cube device this build can open (as `tests::cube_devices`).
fn devices() -> Vec<burn::tensor::Device> {
    #[cfg(feature = "cuda")]
    let _ = konyok_core::link_plugins!(konyok_backend_cuda);
    let mut sel = vec!["cpu", "metal:0", "vulkan:0"];
    if cfg!(feature = "cuda") {
        sel.push("cuda:0");
    }
    sel.iter()
        .filter_map(|s| konyok_backend::open(&s.parse::<konyok_backend::DeviceSpec>().ok()?).ok())
        .collect()
}

fn metal() -> Option<burn::tensor::Device> {
    konyok_backend::open(&"metal:0".parse().ok()?).ok()
}

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u32 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (self.0 >> 33) as u32
    }
    fn unit(&mut self) -> f32 {
        (self.next() % 20001) as f32 / 10000.0 - 1.0
    }
}

/// 2-bit affine, group 128 (as `tests::Affine128`): the pair kernels' format.
#[derive(Debug)]
struct Affine128;
impl Plugin for Affine128 {
    fn id(&self) -> &'static str {
        "test_s5_affine128"
    }
    fn description(&self) -> &'static str {
        "test-only 2-bit affine, group 128"
    }
}
impl QuantFormat for Affine128 {
    fn ggml_type(&self) -> Option<konyok_core::GgmlType> {
        None
    }
    fn block_elems(&self) -> usize {
        128
    }
    fn block_bytes(&self) -> usize {
        34
    }
    fn decode_block(&self, block: &[u8], out: &mut [f32]) -> Result<()> {
        crate::formats::decode_2bit("test_s5_affine128", block, out, 128)
    }
    fn codec(&self) -> BlockCodec {
        BlockCodec::Affine2Bit { group: 128 }
    }
}

fn fmt(id: &str) -> &'static dyn QuantFormat {
    crate::QuantRegistry::get(id).unwrap()
}

fn weight(rng: &mut Rng, fmt: &'static dyn QuantFormat, rows: usize, cols: usize) -> QWeight {
    let bb = fmt.block_bytes();
    let mut w: Vec<u8> = (0..rows * cols / fmt.block_elems() * bb)
        .map(|_| rng.next() as u8)
        .collect();
    for blk in w.chunks_exact_mut(bb) {
        let d = half::f16::from_f32(0.01 + 0.04 * rng.unit());
        blk[..2].copy_from_slice(&d.to_le_bytes());
    }
    QWeight {
        name: format!("s5-{}-{rows}x{cols}", fmt.id()),
        format: fmt,
        rows,
        cols,
        host: SharedBytes::from_vec(w),
        device: None,
        ternary: false,
    }
}

/// The weight's words on `dev` (uploaded, or the prepared device copy).
fn words(w: &QWeight, dev: &burn::tensor::Device) -> CubeTensor {
    let t = match &w.device {
        Some(t) => t.clone(),
        None => upload_words(w.host.as_slice(), dev),
    };
    into_contiguous(to_cube(t, &w.name).unwrap())
}

fn x_of(rng: &mut Rng, [tokens, k]: [usize; 2], dev: &burn::tensor::Device) -> CubeTensor {
    let v: Vec<f32> = (0..tokens * k)
        .map(|i| {
            if i % 53 == 0 {
                20.0 * rng.unit()
            } else {
                rng.unit()
            }
        })
        .collect();
    into_contiguous(
        to_cube_f(
            Tensor::<2>::from_data(TensorData::new(v, [tokens, k]), dev),
            "x",
        )
        .unwrap(),
    )
}

/// A NaN-filled output, contiguous as every kernel output is: `from_data` pads the rows on CUDA
/// and the kernels index linearly.
fn nan2([a, b]: [usize; 2], dev: &burn::tensor::Device) -> CubeTensor {
    into_contiguous(
        to_cube_f(
            Tensor::<2>::from_data(TensorData::new(vec![f32::NAN; a * b], [a, b]), dev),
            "nan",
        )
        .unwrap(),
    )
}

fn nan1(n: usize, dev: &burn::tensor::Device) -> CubeTensor {
    Tensor::<1>::from_data(TensorData::new(vec![f32::NAN; n], [n]), dev)
        .try_into_primitive::<CubeBackend>()
        .unwrap()
}

fn nan_i(n: usize, dev: &burn::tensor::Device) -> CubeTensor {
    to_cube(
        Tensor::<1, Int>::from_data(TensorData::new(vec![i32::MIN; n], [n]), dev),
        "nan",
    )
    .unwrap()
}

/// The values of `t` (rank 1 or 2, f32 or i32) as words, without any padding of its buffer.
pub(super) fn bits(t: &CubeTensor) -> Vec<u32> {
    let n = t.meta.shape().num_elements();
    if t.dtype == DType::I32 {
        let v = Tensor::<1, Int>::from_primitive::<CubeBackend>(t.clone())
            .reshape([n])
            .try_to_vec_as::<i32>()
            .unwrap();
        return v.into_iter().map(|x| x as u32).collect();
    }
    let v = match t.meta.shape().num_dims() {
        1 => Tensor::<1>::from_primitive::<CubeBackend>(t.clone())
            .try_to_vec_as::<f32>()
            .unwrap(),
        _ => Tensor::<2>::from_primitive::<CubeBackend>(t.clone())
            .reshape([n])
            .try_to_vec_as::<f32>()
            .unwrap(),
    };
    v.into_iter().map(f32::to_bits).collect()
}

fn same(what: &str, got: &CubeTensor, want: &CubeTensor) {
    let (g, w) = (bits(got), bits(want));
    assert_eq!(g.len(), w.len(), "{what}: lengths");
    assert!(
        g == w,
        "{what}: _into differs from the wrapper ({} of {} words)",
        g.iter().zip(&w).filter(|(a, b)| a != b).count(),
        g.len()
    );
}

fn ctx_f32(kind: konyok_backend::DeviceKind) -> KernelCtx {
    KernelCtx {
        caps: konyok_backend::BackendCaps {
            cubecl_kernels: true,
            kind,
            ..Default::default()
        },
        numerics: NumericsProfile::F32,
    }
}

/// The Q8_1 activations `launch` makes (the reference for S5a, the inputs of S5b..S5e): the
/// cited `q8_1_quantize{,_t}` launches of `launch` :1786–1826, verbatim.
fn ref_q8(
    x: &CubeTensor,
    tokens: usize,
    k: usize,
    transposed: bool,
) -> (CubeTensor, CubeTensor, CubeTensor) {
    let (client, dev) = (x.client.clone(), x.device.clone());
    let n_blocks = tokens * k / 32;
    let xq = kernel_output(
        client.clone(),
        dev.clone(),
        [n_blocks * 8].into(),
        DType::I32,
    );
    let xd = kernel_output(client.clone(), dev.clone(), [n_blocks].into(), DType::F32);
    let xs = kernel_output(
        client.clone(),
        dev.clone(),
        [if transposed { n_blocks } else { 1 }].into(),
        DType::I32,
    );
    let per = 64u32.min(units_per_cube(&client)) as usize;
    // SAFETY: as in `launch` (n_blocks blocks of 32 values; xq 8 words, xd / xs one value each).
    if transposed {
        // SAFETY: as above
        unsafe {
            kernels::q8_1_quantize_t::launch_unchecked(
                &client,
                grid(n_blocks.div_ceil(per)).unwrap(),
                CubeDim::new_1d(per as u32),
                x.clone().into_tensor_arg(),
                xq.clone().into_tensor_arg(),
                xd.clone().into_tensor_arg(),
                xs.clone().into_tensor_arg(),
                n_blocks as u32,
            );
        }
    } else {
        // SAFETY: as above
        unsafe {
            kernels::q8_1_quantize::launch_unchecked(
                &client,
                grid(n_blocks.div_ceil(per)).unwrap(),
                CubeDim::new_1d(per as u32),
                x.clone().into_tensor_arg(),
                xq.clone().into_tensor_arg(),
                xd.clone().into_tensor_arg(),
                n_blocks as u32,
            );
        }
    }
    (xq, xd, xs)
}

#[test]
fn s5_a_q8_x() {
    let mut rng = Rng(1);
    for dev in devices() {
        let (tokens, k) = (3usize, 512usize);
        let x = x_of(&mut rng, [tokens, k], &dev);
        let nb = tokens * k / 32;
        let (wq, wd, _) = ref_q8(&x, tokens, k, false);
        let (xq, xd) = (nan_i(nb * 8, &dev), nan1(nb, &dev));
        q8_x_into([&x], [&xq, &xd], [tokens, k]).unwrap();
        same(&format!("{dev:?} q8_x xq"), &xq, &wq);
        same(&format!("{dev:?} q8_x xd"), &xd, &wd);
        let (wq, wd, ws) = ref_q8(&x, tokens, k, true);
        let (xq, xd, xs) = (nan_i(nb * 8, &dev), nan1(nb, &dev), nan_i(nb, &dev));
        q8_xt_into([&x], [&xq, &xd, &xs], [tokens, k]).unwrap();
        same(&format!("{dev:?} q8_xt xq"), &xq, &wq);
        same(&format!("{dev:?} q8_xt xd"), &xd, &wd);
        same(&format!("{dev:?} q8_xt xs"), &xs, &ws);
    }
}

#[test]
fn s5_b_rows() {
    let mut rng = Rng(2);
    for dev in devices() {
        let f = fmt("q2_0");
        let codec = CubeCodec::of(f).unwrap();
        for (rows, k, tokens) in [(37usize, 512usize, 1usize), (20, 256, 3), (9, 1024, 8)] {
            let w = weight(&mut rng, f, rows, k);
            let (wt, x) = (words(&w, &dev), x_of(&mut rng, [tokens, k], &dev));
            if !(plane32(&x.client) || units_per_cube(&x.client) == 1) {
                continue;
            }
            let rb = row_bytes(f, k).unwrap();
            let want = launch(
                codec,
                MODE_Q8,
                &wt,
                &x,
                rows,
                k,
                tokens,
                rb,
                GemvKernel::Rows(0),
                None,
            )
            .unwrap();
            let (xq, xd, xs) = ref_q8(&x, tokens, k, true);
            let out = nan2([tokens, rows], &dev);
            rows_into(
                [&wt, &xq, &xd, &xs],
                [&out],
                [rows, k, tokens, rb],
                codec.group,
                0,
            )
            .unwrap();
            same(&format!("{dev:?} rows {rows}x{k} t{tokens}"), &out, &want);
        }
    }
}

/// `ins = [w, xq, xd, x]` of the plane / cube GEMV: Q8_1 activations in Q8 mode, the
/// placeholders `launch` makes in F32 mode.
fn gemv_ins(x: &CubeTensor, tokens: usize, k: usize, mode: u32) -> (CubeTensor, CubeTensor) {
    if mode == MODE_Q8 {
        let (xq, xd, _) = ref_q8(x, tokens, k, false);
        (xq, xd)
    } else {
        let (c, d) = (x.client.clone(), x.device.clone());
        (
            kernel_output(c.clone(), d.clone(), [4].into(), DType::I32),
            kernel_output(c, d, [1].into(), DType::F32),
        )
    }
}

#[test]
fn s5_c_plane() {
    let _uni = universal::select_on_thread(universal::UniSelect::Off);
    let mut rng = Rng(3);
    for dev in devices() {
        for (id, mode) in [
            ("q2_0", MODE_F32),
            ("q2_0", MODE_Q8),
            ("q8_0", MODE_F32),
            ("q8_0", MODE_Q8),
        ] {
            let f = fmt(id);
            let codec = CubeCodec::of(f).unwrap();
            let (rows, k, tokens) = (37usize, 512usize, 2usize);
            let w = weight(&mut rng, f, rows, k);
            let (wt, x) = (words(&w, &dev), x_of(&mut rng, [tokens, k], &dev));
            if !seg32(&x.client) {
                break;
            }
            let rb = row_bytes(f, k).unwrap();
            let want = launch(
                codec,
                mode,
                &wt,
                &x,
                rows,
                k,
                tokens,
                rb,
                GemvKernel::Plane,
                None,
            )
            .unwrap();
            let out = nan2([tokens, rows], &dev);
            if mode == MODE_F32 && codec.kind == KIND_SYMINT8 && q8f_depth() > 0 {
                plane_q8f_into([&wt, &x], [&out], [rows, k, tokens, rb]).unwrap();
                same(&format!("{dev:?} plane_q8f {id}"), &out, &want);
                continue;
            }
            let (xq, xd) = gemv_ins(&x, tokens, k, mode);
            plane_into(
                [&wt, &xq, &xd, &x],
                [&out],
                [rows, k, tokens, rb],
                codec,
                mode,
            )
            .unwrap();
            same(&format!("{dev:?} plane {id} mode {mode}"), &out, &want);
        }
    }
}

#[test]
fn s5_d_cube() {
    let _uni = universal::select_on_thread(universal::UniSelect::Off);
    let mut rng = Rng(4);
    for dev in devices() {
        for (id, mode) in [
            ("q2_0", MODE_F32),
            ("q2_0", MODE_Q8),
            ("q8_0", MODE_F32),
            ("q8_0", MODE_Q8),
        ] {
            let f = fmt(id);
            let codec = CubeCodec::of(f).unwrap();
            for (rows, k, tokens) in [(37usize, 512usize, 1usize), (9, 256, 5)] {
                let w = weight(&mut rng, f, rows, k);
                let (wt, x) = (words(&w, &dev), x_of(&mut rng, [tokens, k], &dev));
                let rb = row_bytes(f, k).unwrap();
                let want = launch(
                    codec,
                    mode,
                    &wt,
                    &x,
                    rows,
                    k,
                    tokens,
                    rb,
                    GemvKernel::Cube,
                    None,
                )
                .unwrap();
                let (xq, xd) = gemv_ins(&x, tokens, k, mode);
                let out = nan2([tokens, rows], &dev);
                cube_into(
                    [&wt, &xq, &xd, &x],
                    [&out],
                    [rows, k, tokens, rb],
                    codec,
                    mode,
                )
                .unwrap();
                same(
                    &format!("{dev:?} cube {id} mode {mode} {rows}x{k} t{tokens}"),
                    &out,
                    &want,
                );
            }
        }
    }
}

#[test]
fn s5_e_gemm_q8() {
    let mut rng = Rng(5);
    for dev in devices() {
        for id in ["q2_0", "q8_0"] {
            let f = fmt(id);
            let codec = CubeCodec::of(f).unwrap();
            for (rows, k, tokens) in [(70usize, 256usize, 20usize), (65, 512, 70)] {
                let w = weight(&mut rng, f, rows, k);
                let (wt, x) = (words(&w, &dev), x_of(&mut rng, [tokens, k], &dev));
                let tc = tokens > GEMM_MMA_MIN_TOKENS && use_tensor_cores(&x.client);
                if tokens > GEMM_MMA_MIN_TOKENS && !tc {
                    continue;
                }
                let rb = row_bytes(f, k).unwrap();
                let want = launch(
                    codec,
                    MODE_Q8,
                    &wt,
                    &x,
                    rows,
                    k,
                    tokens,
                    rb,
                    GemvKernel::Auto,
                    None,
                )
                .unwrap();
                let (xq, xd, _) = ref_q8(&x, tokens, k, false);
                let out = nan2([tokens, rows], &dev);
                if tc {
                    gemm_q8_tc_into([&wt, &xq, &xd], [&out], [rows, k, tokens, rb], codec).unwrap();
                } else {
                    gemm_q8_into([&wt, &xq, &xd], [&out], [rows, k, tokens, rb], codec).unwrap();
                }
                same(
                    &format!("{dev:?} gemm_q8 {id} tc {tc} {rows}x{k} t{tokens}"),
                    &out,
                    &want,
                );
            }
        }
    }
}

#[test]
fn s5_f_gemm_f32() {
    let mut rng = Rng(6);
    for dev in devices() {
        for id in ["q2_0", "q8_0"] {
            let f = fmt(id);
            let codec = CubeCodec::of(f).unwrap();
            let (rows, k, tokens) = (72usize, 512usize, 20usize);
            let w = weight(&mut rng, f, rows, k);
            let (wt, x) = (words(&w, &dev), x_of(&mut rng, [tokens, k], &dev));
            let rb = row_bytes(f, k).unwrap();
            let threads = gemm_f32_threads(units_per_cube(&x.client));
            let want = launch(
                codec,
                MODE_F32,
                &wt,
                &x,
                rows,
                k,
                tokens,
                rb,
                GemvKernel::Auto,
                Some(threads),
            )
            .unwrap();
            let out = nan2([tokens, rows], &dev);
            gemm_f32_into([&wt, &x], [&out], [rows, k, tokens, rb], codec, threads).unwrap();
            same(&format!("{dev:?} gemm_f32 {id}"), &out, &want);
            if !use_simdgroup_f32(&x.client) {
                continue;
            }
            let _uni = universal::select_on_thread(universal::UniSelect::Off);
            let _tops = tensor_ops::select_on_thread(tensor_ops::TopsSelect::Off);
            let want = launch(
                codec,
                MODE_F32,
                &wt,
                &x,
                rows,
                k,
                tokens,
                rb,
                GemvKernel::Auto,
                None,
            )
            .unwrap();
            let tile = SgTile::for_shape(tokens, k);
            let padded = nan2([tokens.div_ceil(tile.tokens()) * tile.tokens(), rows], &dev);
            gemm_f32_sg_into([&wt, &x], [&padded], [rows, k, tokens, rb], codec).unwrap();
            let got = bits(&padded);
            assert!(
                got[..tokens * rows] == bits(&want)[..],
                "{dev:?} gemm_f32_sg {id}: _into differs from the wrapper"
            );
        }
    }
}

#[test]
fn s5_g_pairs() {
    let _uni = universal::select_on_thread(universal::UniSelect::Off);
    let mut rng = Rng(7);
    for dev in devices() {
        let codec = CubeCodec::of(&Affine128).unwrap();
        for (rows, k) in [(37usize, 512usize), (1030, 2048)] {
            let w = weight(&mut rng, &Affine128, rows, k);
            let (wt, x) = (words(&w, &dev), x_of(&mut rng, [1, k], &dev));
            if !plane32(&x.client) {
                break;
            }
            let rb = row_bytes(&Affine128, k).unwrap();
            for rpw in [2u32, 4] {
                let want = launch(
                    codec,
                    MODE_F32,
                    &wt,
                    &x,
                    rows,
                    k,
                    1,
                    rb,
                    GemvKernel::Pairs(rpw),
                    None,
                )
                .unwrap();
                let out = nan2([1, rows], &dev);
                pairs_into([&wt, &x], [&out], [rows, k, 1, rb], rpw).unwrap();
                same(&format!("{dev:?} pairs {rows}x{k} rpw {rpw}"), &out, &want);
            }
        }
    }
}

#[test]
fn s5_h_pairs_tok() {
    let mut rng = Rng(8);
    for dev in devices() {
        let (k, tokens) = (512usize, 3usize);
        let x = x_of(&mut rng, [tokens, k], &dev);
        if !plane32(&x.client) {
            continue;
        }
        let all = [37usize, 20, 9];
        let ws: Vec<CubeTensor> = all
            .iter()
            .map(|&r| words(&weight(&mut rng, &Affine128, r, k), &dev))
            .collect();
        for n in 1..=3 {
            let want = launch_tok(&ws[..n], &x, &all[..n], k, tokens, 2).unwrap();
            let rows: [usize; 3] = std::array::from_fn(|i| if i < n { all[i] } else { 0 });
            let outs: Vec<CubeTensor> = (0..3)
                .map(|i| {
                    if i < n {
                        nan2([tokens, all[i]], &dev)
                    } else {
                        nan1(1, &dev)
                    }
                })
                .collect();
            let (xs, sx) = (nan2([tokens, k], &dev), nan1(tokens * k / 16, &dev));
            let w = |i: usize| &ws[i.min(n - 1)];
            pairs_tok_into(
                [w(0), w(1), w(2), &x],
                [&xs, &sx, &outs[0], &outs[1], &outs[2]],
                rows,
                [k, tokens],
                2,
            )
            .unwrap();
            for i in 0..n {
                same(
                    &format!("{dev:?} pairs_tok n{n} out{i}"),
                    &outs[i],
                    &want[i],
                );
            }
        }
    }
}

#[test]
fn s5_i_pairs_multi() {
    let mut rng = Rng(9);
    for dev in devices() {
        let k = 512usize;
        let all = [37usize, 20, 9];
        let ws: Vec<CubeTensor> = all
            .iter()
            .map(|&r| words(&weight(&mut rng, &Affine128, r, k), &dev))
            .collect();
        for tokens in [1usize, 3] {
            let x = x_of(&mut rng, [tokens, k], &dev);
            if !plane32(&x.client) {
                break;
            }
            for n in 2..=3 {
                let want = launch_multi(&ws[..n], &x, &all[..n], k, tokens, 2).unwrap();
                let rows: [usize; 3] = std::array::from_fn(|i| if i < n { all[i] } else { 0 });
                let outs: Vec<CubeTensor> = (0..3)
                    .map(|i| {
                        if i < n {
                            nan2([tokens, all[i]], &dev)
                        } else {
                            nan1(1, &dev)
                        }
                    })
                    .collect();
                let w2 = if n == 3 { &ws[2] } else { &ws[1] };
                pairs_multi_into(
                    [&ws[0], &ws[1], w2, &x],
                    [&outs[0], &outs[1], &outs[2]],
                    rows,
                    [k, tokens],
                    2,
                )
                .unwrap();
                for i in 0..n {
                    same(
                        &format!("{dev:?} pairs_multi n{n} t{tokens} out{i}"),
                        &outs[i],
                        &want[i],
                    );
                }
            }
        }
    }
}

#[test]
fn s5_j_plane_q8_multi() {
    let mut rng = Rng(10);
    let f = fmt("q8_0");
    let c = ctx_f32(konyok_backend::BackendCaps::default().kind);
    for dev in devices() {
        let cols = 512usize;
        for (all, swiglu) in [
            (vec![40usize, 24, 16], false),
            (vec![40, 24], false),
            (vec![40, 40], true),
        ] {
            let ws: Vec<QWeight> = all
                .iter()
                .map(|&r| {
                    CubeQMatmul
                        .prepare(weight(&mut rng, f, r, cols), &dev)
                        .unwrap()
                })
                .collect();
            let refs: Vec<&QWeight> = ws.iter().collect();
            let xv: Vec<f32> = (0..cols).map(|_| rng.unit()).collect();
            let xt = Tensor::<2>::from_data(TensorData::new(xv, [1, cols]), &dev);
            let Some(want) = q8_multi(&refs, &xt, &c, swiglu).unwrap() else {
                break;
            };
            let x = into_contiguous(to_cube_f(xt, "x").unwrap());
            let wt: Vec<CubeTensor> = ws.iter().map(|w| words(w, &dev)).collect();
            let n_out = if swiglu { 1 } else { all.len() };
            let outs: Vec<CubeTensor> = (0..3)
                .map(|i| {
                    if i < n_out {
                        nan2([1, all[i]], &dev)
                    } else {
                        nan1(1, &dev)
                    }
                })
                .collect();
            let w2 = wt.get(2).unwrap_or(&wt[1]);
            let rb = row_bytes(f, cols).unwrap();
            plane_q8_multi_into(
                [&wt[0], &wt[1], w2, &x],
                [&outs[0], &outs[1], &outs[2]],
                &all,
                [cols, rb],
                swiglu,
            )
            .unwrap();
            for (i, w) in want.iter().enumerate() {
                let w = w.clone().try_into_primitive::<CubeBackend>().unwrap();
                same(
                    &format!("{dev:?} plane_q8_multi {all:?} swiglu {swiglu} out{i}"),
                    &outs[i],
                    &w,
                );
            }
        }
    }
}

#[test]
fn s5_l_pairs2_plain2() {
    let Some(dev) = metal() else { return };
    let c = ctx_f32(konyok_backend::DeviceKind::Metal);
    let mut rng = Rng(12);
    for (q, p, cols, tokens, id) in [
        (
            [700usize, 300usize],
            [5usize, 9usize],
            1024usize,
            3usize,
            "f16",
        ),
        ([96, 33], [17, 1], 512, 8, "f32"),
    ] {
        let pf = crate::QuantRegistry::require(id).unwrap();
        let plain_w = |rng: &mut Rng, rows: usize| {
            let bytes: Vec<u8> = (0..rows * cols)
                .flat_map(|_| {
                    let v = 0.05 * (rng.unit() - 0.5);
                    if id == "f16" {
                        half::f16::from_f32(v).to_le_bytes().to_vec()
                    } else {
                        v.to_le_bytes().to_vec()
                    }
                })
                .collect();
            let w = QWeight {
                name: format!("s5-{id}-{rows}x{cols}"),
                format: pf,
                rows,
                cols,
                host: SharedBytes::from_vec(bytes),
                device: None,
                ternary: false,
            };
            plain::CubePlainQMatmul.prepare(w, &dev).unwrap()
        };
        let ws: Vec<QWeight> = q
            .iter()
            .map(|&r| {
                CubeQMatmul
                    .prepare(weight(&mut rng, &Affine128, r, cols), &dev)
                    .unwrap()
            })
            .collect();
        let ps: Vec<QWeight> = p.iter().map(|&r| plain_w(&mut rng, r)).collect();
        let mk = |rng: &mut Rng| {
            Tensor::<2>::from_data(
                TensorData::new(
                    (0..tokens * cols).map(|_| rng.unit()).collect::<Vec<f32>>(),
                    [tokens, cols],
                ),
                &dev,
            )
        };
        let (xt, xpt) = (mk(&mut rng), mk(&mut rng));
        let (wr, pr): (Vec<&QWeight>, Vec<&QWeight>) = (ws.iter().collect(), ps.iter().collect());
        let (a, b) = CubeQMatmul
            .matmul_many_plain(&wr, xt.clone(), &pr, xpt.clone(), &c, GemvKernel::Pairs(2))
            .unwrap()
            .expect("fused launch applies");
        let x = into_contiguous(to_cube_f(xt, "x").unwrap());
        let xp = into_contiguous(to_cube_f(xpt, "xp").unwrap());
        let (w0, w1, p0, p1) = (
            words(&ws[0], &dev),
            words(&ws[1], &dev),
            words(&ps[0], &dev),
            words(&ps[1], &dev),
        );
        let outs: Vec<CubeTensor> = q
            .iter()
            .chain(&p)
            .map(|&r| nan2([tokens, r], &dev))
            .collect();
        let pelem = plain::elem_of(pf).unwrap();
        pairs2_plain2_into(
            [&w0, &w1, &x, &p0, &p1, &xp],
            [&outs[0], &outs[1], &outs[2], &outs[3]],
            q,
            p,
            [cols, tokens],
            2,
            pelem,
        )
        .unwrap();
        for (i, w) in a.into_iter().chain(b).enumerate() {
            let w = w.try_into_primitive::<CubeBackend>().unwrap();
            same(
                &format!("pairs2_plain2 {q:?} {p:?} {id} out{i}"),
                &outs[i],
                &w,
            );
        }
    }
}
