// SPDX-License-Identifier: Apache-2.0

//! The benches proper (compiled only with a CubeCL runtime). See `benches/quant.rs`.

use burn::tensor::{Int, Tensor, TensorData};
use criterion::Criterion;
use cubecl::server::Handle;
use konyok_backend::burn_cubecl::{CubeBackend, tensor::CubeTensor};
use konyok_backend::cubecl;
use konyok_bench::formats::{self, Fmt, MoeShape};
use konyok_bench::gpu::{bench, warm};
use konyok_bench::{Rng, Work, cold_copies, ggml, not_available, rel_err, selected, set_error};
use konyok_core::{Plugin, Result, SharedBytes};
use konyok_ops::{KernelCtx, NumericsProfile};
use konyok_quant::cube::int8_gemm;
use konyok_quant::cube::tensor_ops::{self, TopsMode, TopsTile};
use konyok_quant::cube::universal::{self, UniSelect};
use konyok_quant::cube::{CubeQMatmul, GemvKernel};
use konyok_quant::{BlockCodec, QMatmulKernel, QWeight, QuantFormat, QuantRegistry};

/// Prism PQ2_0 (the format plugin lives in plugins/konyok-format-prism, which depends on this crate):
/// the 2-bit affine codec at group 128.
#[derive(Debug)]
struct Pq2_0;
impl Plugin for Pq2_0 {
    fn id(&self) -> &'static str {
        "pq2_0"
    }
    fn description(&self) -> &'static str {
        "Prism PQ2_0 (bench copy): 128 x 2-bit, f16 scale"
    }
}
impl QuantFormat for Pq2_0 {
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
        konyok_quant::decode_2bit("pq2_0", block, out, 128)
    }
    fn codec(&self) -> BlockCodec {
        BlockCodec::Affine2Bit { group: 128 }
    }
}
static PQ2_0: Pq2_0 = Pq2_0;

/// hh's format for `f`, where this crate has a kernel for it.
fn konyok_format(f: Fmt) -> Option<&'static dyn QuantFormat> {
    match f {
        Fmt::Pq2_0 => Some(&PQ2_0),
        Fmt::Q2_0 | Fmt::Q8_0 => QuantRegistry::get(f.konyok_id()),
        _ => None,
    }
}

const NO_HH: &str = "no CubeCL kernel for this format on this branch";

struct Gpu {
    dev: burn::tensor::Device,
    ctx: KernelCtx,
    client: cubecl::client::Client,
    /// The ggml reference runs (Metal, hand MSL through the passthrough).
    msl: bool,
}

fn open() -> Option<Gpu> {
    let spec = konyok_quant::knobs::bench::get()
        .device
        .clone()
        .unwrap_or_else(|| "metal:0".into());
    let (dev, caps) = match spec.parse().and_then(|s| konyok_backend::open_with_caps(&s)) {
        Ok(v) => v,
        Err(e) => {
            eprintln!("konyok-quant benches: cannot open {spec}: {e}");
            return None;
        }
    };
    let probe = Tensor::<1, Int>::from_data(TensorData::new(vec![0i32; 4], [4]), &dev);
    let client = cube_i(&probe).client;
    let msl = tensor_ops::runs_msl(&client);
    Some(Gpu {
        dev,
        ctx: KernelCtx {
            caps,
            numerics: NumericsProfile::F32,
        },
        client,
        msl,
    })
}

fn cube_i(t: &Tensor<1, Int>) -> CubeTensor {
    t.clone().try_into_primitive::<CubeBackend>().unwrap()
}

fn handle_f(t: &Tensor<2>) -> Handle {
    t.clone()
        .try_into_primitive::<CubeBackend>()
        .unwrap()
        .handle
}

fn read_f32(client: &cubecl::client::Client, h: &Handle) -> Vec<f32> {
    let b = client.read_one(h.clone()).unwrap();
    b.as_chunks::<4>()
        .0
        .iter()
        .map(|c| f32::from_le_bytes(*c))
        .collect()
}

fn upload(client: &cubecl::client::Client, bytes: &[u8]) -> Handle {
    let mut v = bytes.to_vec();
    v.resize(bytes.len() + 64, 0);
    client.create_from_slice(&v)
}

fn seed(s: &str) -> u64 {
    s.bytes().fold(0x9e37_79b9_7f4a_7c15u64, |h, b| {
        (h ^ u64::from(b)).wrapping_mul(0x100_0000_01b3)
    })
}

fn qweight(
    fmt: &'static dyn QuantFormat,
    rows: usize,
    cols: usize,
    bytes: Vec<u8>,
    dev: &burn::tensor::Device,
) -> QWeight {
    let w = QWeight {
        name: format!("{}-{rows}x{cols}", fmt.id()),
        format: fmt,
        rows,
        cols,
        host: SharedBytes::from_vec(bytes),
        device: None,
        ternary: false,
    };
    CubeQMatmul.prepare(w, dev).unwrap()
}

/// The device words of a prepared weight (the same buffer the hh kernel reads).
fn words(w: &QWeight) -> Handle {
    cube_i(w.device.as_ref().unwrap()).handle
}

fn ids(group: &str, contenders: &[&str], case: &str) -> Vec<String> {
    contenders
        .iter()
        .map(|c| format!("{group}/{c}/{case}"))
        .collect()
}

fn reference(g: &Gpu, f: Fmt) -> std::result::Result<ggml::Mv, String> {
    if !g.msl {
        return Err("ggml's Metal kernels need the Metal (MSL) runtime".into());
    }
    ggml::Mv::new(f)
}

fn gemv(c: &mut Criterion, g: &Gpu) {
    for fmt in Fmt::ALL {
        let group = format!("gemv/{}", fmt.ggml_name());
        let hh: Vec<(&str, GemvKernel)> = match fmt {
            Fmt::Pq2_0 | Fmt::Q2_0 => vec![("hh", GemvKernel::Auto), ("konyok-uni", GemvKernel::Uni)],
            Fmt::Q8_0 => vec![("hh", GemvKernel::Auto)],
            _ => vec![],
        };
        let mut names: Vec<&str> = hh.iter().map(|(n, _)| *n).collect();
        names.push("ggml");
        let cases: Vec<_> = formats::gemv_shapes(fmt)
            .iter()
            .filter(|s| selected(&ids(&group, &names, &s.label())))
            .collect();
        if cases.is_empty() {
            continue;
        }
        let refk = reference(g, fmt);
        let mut bg = c.benchmark_group(&group);
        for s in cases {
            let (rows, cols, case) = (s.rows, s.cols, s.label());
            let mut rng = Rng(seed(&case) ^ seed(fmt.ggml_name()));
            let bytes = fmt.random_weight(&mut rng, rows, cols);
            let wbytes = bytes.len();
            let copies = cold_copies(wbytes, 1024);
            let hf = konyok_format(fmt);
            let ws: Vec<QWeight> = match hf {
                Some(f) => (0..copies)
                    .map(|_| qweight(f, rows, cols, bytes.clone(), &g.dev))
                    .collect(),
                None => Vec::new(),
            };
            let handles: Vec<Handle> = if ws.is_empty() {
                (0..copies).map(|_| upload(&g.client, &bytes)).collect()
            } else {
                ws.iter().map(words).collect()
            };
            let xt =
                Tensor::<2>::from_data(TensorData::new(rng.activations(cols), [1, cols]), &g.dev);
            let xh = handle_f(&xt);
            let out = g.client.empty(4 * rows);
            let work = Work::bytes(wbytes);
            let want = refk.as_ref().ok().map(|mv| {
                mv.launch(&g.client, &handles[0], &xh, &out, rows, cols, 1);
                read_f32(&g.client, &out)
            });
            if hh.is_empty() {
                not_available(&group, &case, "hh", NO_HH);
            }
            for &(name, kern) in &hh {
                let mut run = |i: u64| {
                    let _ = CubeQMatmul
                        .matmul_with(&ws[i as usize % copies], xt.clone(), &g.ctx, kern)
                        .unwrap();
                };
                warm(&g.dev, 3, &mut run);
                if let Some(want) = &want {
                    let got = CubeQMatmul
                        .matmul_with(&ws[0], xt.clone(), &g.ctx, kern)
                        .unwrap()
                        .try_to_vec_as::<f32>()
                        .unwrap();
                    set_error(&group, &case, name, rel_err(&got, want));
                }
                bench(&mut bg, &group, &case, name, work, &g.dev, run);
            }
            match &refk {
                Ok(mv) => {
                    let mut run = |i: u64| {
                        mv.launch(
                            &g.client,
                            &handles[i as usize % copies],
                            &xh,
                            &out,
                            rows,
                            cols,
                            1,
                        )
                    };
                    warm(&g.dev, 3, &mut run);
                    bench(&mut bg, &group, &case, "ggml", work, &g.dev, run);
                }
                Err(e) => not_available(&group, &case, "ggml", e),
            }
        }
        bg.finish();
    }
}

/// Turns code 3 of 2-bit blocks (scale, then codes) into code 1: the codes of the ternary models
/// these shapes come from, which the int8 GEMMs are built for.
fn ternary(blocks: &mut [u8], block_bytes: usize) {
    for block in blocks.chunks_exact_mut(block_bytes) {
        for codes in &mut block[2..] {
            *codes &= !((*codes & (*codes >> 1) & 0x55) << 1);
        }
    }
}

fn gemm(c: &mut Criterion, g: &Gpu) {
    let fmt = Fmt::Pq2_0;
    let group = format!("gemm/{}", fmt.ggml_name());
    let names = [
        "konyok-tops-half",
        "konyok-tops-hilo",
        "konyok-tops-int8",
        "konyok-uni-cmma",
        "konyok-int8",
        "ggml",
    ];
    let tokens = formats::PREFILL_TOKENS;
    let cases: Vec<_> = formats::GEMM_SHAPES
        .iter()
        .filter(|s| selected(&ids(&group, &names, &format!("{} t{tokens}", s.label()))))
        .collect();
    if cases.is_empty() {
        return;
    }
    let mut bg = c.benchmark_group(&group);
    for s in cases {
        let (rows, cols, case) = (s.rows, s.cols, format!("{} t{tokens}", s.label()));
        let mut rng = Rng(seed(&case));
        let mut bytes = fmt.random_weight(&mut rng, rows, cols);
        ternary(&mut bytes, fmt.block_bytes());
        let w = qweight(&PQ2_0, rows, cols, bytes, &g.dev);
        let wh = words(&w);
        let rb = fmt.row_bytes(cols);
        let xt = Tensor::<2>::from_data(
            TensorData::new(rng.activations(tokens * cols), [tokens, cols]),
            &g.dev,
        );
        let xh = handle_f(&xt);
        let out = g.client.empty(4 * tokens * rows);
        let work = Work::flops(2.0 * (rows * cols * tokens) as f64);
        let tile = TopsTile::for_shape(rows, cols);
        let tops = |mode: TopsMode| {
            tensor_ops::gemm_with(
                &g.client, mode, tile, &wh, &xh, &out, rows, cols, tokens, rb, 128,
            )
            .unwrap()
        };
        let mut want = None;
        if g.msl {
            tops(TopsMode::HiLo);
            want = Some(read_f32(&g.client, &out));
            for (name, mode) in [
                ("konyok-tops-half", TopsMode::HalfScaled),
                ("konyok-tops-hilo", TopsMode::HiLo),
                ("konyok-tops-int8", TopsMode::Int8),
            ] {
                warm(&g.dev, 2, |_| tops(mode));
                if let Some(want) = &want {
                    tops(mode);
                    set_error(
                        &group,
                        &case,
                        name,
                        rel_err(&read_f32(&g.client, &out), want),
                    );
                }
                bench(&mut bg, &group, &case, name, work, &g.dev, |_| tops(mode));
            }
        } else {
            for name in ["konyok-tops-half", "konyok-tops-hilo", "konyok-tops-int8"] {
                not_available(&group, &case, name, "the tensor-op GEMM is Metal MSL only");
            }
        }
        let input: CubeTensor = xt.clone().try_into_primitive::<CubeBackend>().unwrap();
        let packed = cube_i(w.device.as_ref().unwrap());
        let fragment = universal::with_selected(UniSelect::Gemm, || {
            universal::gemm_wanted(&g.client, rows, cols, 128)
        });
        let uni = || {
            let fragment = fragment.expect("a half cooperative-matrix shape");
            universal::gemm(fragment, &packed, &input, rows, cols, tokens, rb, 128).unwrap()
        };
        let int8 = || {
            let codes = int8_gemm::quantize(&input, tokens, cols).unwrap();
            int8_gemm::gemm(&packed, &codes, rows, rb, 128).unwrap()
        };
        let portable: [(&str, bool, &dyn Fn() -> CubeTensor); 2] = [
            ("konyok-uni-cmma", fragment.is_some(), &uni),
            ("konyok-int8", int8_gemm::applies(&g.client, 128, cols), &int8),
        ];
        for (name, runs, run) in portable {
            if !runs {
                not_available(&group, &case, name, "no cooperative-matrix shape for it");
                continue;
            }
            warm(&g.dev, 3, |_| drop(run()));
            if let Some(want) = &want {
                let got = read_f32(&g.client, &run().handle);
                set_error(&group, &case, name, rel_err(&got, want));
            }
            bench(&mut bg, &group, &case, name, work, &g.dev, |_| drop(run()));
        }
        match if g.msl {
            ggml::Mm::new(fmt, rows, cols, tokens)
        } else {
            Err("ggml's Metal kernels need the Metal (MSL) runtime".into())
        } {
            Ok(mm) => {
                let run = |_| mm.launch(&g.client, &wh, &xh, &out, rows, cols, tokens);
                warm(&g.dev, 2, run);
                if let Some(want) = &want {
                    set_error(
                        &group,
                        &case,
                        "ggml",
                        rel_err(&read_f32(&g.client, &out), want),
                    );
                }
                bench(&mut bg, &group, &case, "ggml", work, &g.dev, run);
            }
            Err(e) => not_available(&group, &case, "ggml", &e),
        }
    }
    bg.finish();
}

/// `gemm-kq/<fmt>`: the hand-written MSL k-quant prefill GEMM (`cube::kq`, what the engine runs
/// for every Q8_0 / Q4_K / Q5_K / Q6_K weight at pp512) against ggml's `kernel_mul_mm_tensor`:
/// `konyok-msl` (half activations, the default), `konyok-msl-hilo` (the f32-accurate hi/lo split),
/// `ggml`; `err` vs `konyok-msl`. (`gemm/q4_K` has the `#[cube]` port as well.)
fn gemm_kq(c: &mut Criterion, g: &Gpu) {
    use konyok_quant::cube::kq::{self, KqFmt};
    let tokens = formats::PREFILL_TOKENS;
    let names = ["konyok-msl", "konyok-msl-hilo", "ggml"];
    for (fmt, kf) in [
        (Fmt::Q8_0, KqFmt::Q8_0),
        (Fmt::Q4K, KqFmt::Q4K),
        (Fmt::Q5K, KqFmt::Q5K),
        (Fmt::Q6K, KqFmt::Q6K),
    ] {
        let group = format!("gemm-kq/{}", fmt.ggml_name());
        let cases: Vec<_> = formats::GEMM_SHAPES_Q4K
            .iter()
            .filter(|s| selected(&ids(&group, &names, &format!("{} t{tokens}", s.label()))))
            .collect();
        if cases.is_empty() {
            continue;
        }
        let mut bg = c.benchmark_group(&group);
        for s in cases {
            let (rows, cols, case) = (s.rows, s.cols, format!("{} t{tokens}", s.label()));
            if !g.msl {
                for n in names {
                    not_available(&group, &case, n, "Metal (MSL) only");
                }
                continue;
            }
            let mut rng = Rng(seed(&case));
            let bytes = fmt.random_weight(&mut rng, rows, cols);
            let w = cube_i(&konyok_quant::cube::upload_words(&bytes, &g.dev));
            let xt = Tensor::<2>::from_data(
                TensorData::new(rng.activations(tokens * cols), [tokens, cols]),
                &g.dev,
            );
            let xc: CubeTensor = xt.clone().try_into_primitive::<CubeBackend>().unwrap();
            let work = Work::flops(2.0 * (rows * cols * tokens) as f64);
            let hand = |mode: TopsMode| {
                kq::gemm_raw(&g.client, kf, &w, &xc, rows, cols, tokens, mode).unwrap()
            };
            let want = read_f32(&g.client, &hand(TopsMode::Half).handle);
            for (name, mode) in [("konyok-msl", TopsMode::Half), ("konyok-msl-hilo", TopsMode::HiLo)] {
                warm(&g.dev, 2, |_| drop(hand(mode)));
                if name != "konyok-msl" {
                    let got = read_f32(&g.client, &hand(mode).handle);
                    set_error(&group, &case, name, rel_err(&got, &want));
                }
                bench(&mut bg, &group, &case, name, work, &g.dev, |_| {
                    drop(hand(mode))
                });
            }
            match ggml::Mm::new(fmt, rows, cols, tokens) {
                Ok(mm) => {
                    let out = g.client.empty(4 * tokens * rows);
                    let run =
                        |_| mm.launch(&g.client, &w.handle, &xc.handle, &out, rows, cols, tokens);
                    warm(&g.dev, 2, run);
                    set_error(
                        &group,
                        &case,
                        "ggml",
                        rel_err(&read_f32(&g.client, &out), &want),
                    );
                    bench(&mut bg, &group, &case, "ggml", work, &g.dev, run);
                }
                Err(e) => not_available(&group, &case, "ggml", &e),
            }
        }
        bg.finish();
    }
}

/// Routing: `n` sets of `k` distinct experts.
fn routes(rng: &mut Rng, n: usize, experts: usize, k: usize) -> Vec<Vec<usize>> {
    (0..n)
        .map(|_| {
            let mut v: Vec<usize> = Vec::with_capacity(k);
            while v.len() < k {
                let e = (rng.next_u64() % experts as u64) as usize;
                if !v.contains(&e) {
                    v.push(e);
                }
            }
            v
        })
        .collect()
}

fn moe_label(m: &MoeShape) -> String {
    format!("{} e{} k{}", m.shape.label(), m.experts, m.k)
}

fn moe_gemv(c: &mut Criterion, g: &Gpu) {
    for m in formats::MOE_GEMV {
        let (fmt, rows, cols, k) = (m.fmt, m.shape.rows, m.shape.cols, m.k);
        let group = format!("moe-gemv/{}", fmt.ggml_name());
        let case = moe_label(m);
        if !selected(&ids(&group, &["konyok-loop", "ggml"], &case)) {
            continue;
        }
        let mut rng = Rng(seed(&case) ^ seed(fmt.ggml_name()));
        let bank = fmt.random_weight(&mut rng, m.experts * rows, cols);
        let eb = fmt.row_bytes(cols) * rows;
        let bank_h = upload(&g.client, &bank);
        let rs = routes(&mut rng, 64, m.experts, k);
        let ids_h: Vec<Handle> = rs
            .iter()
            .map(|r| {
                g.client.create_from_slice(
                    &r.iter()
                        .flat_map(|&e| (e as i32).to_le_bytes())
                        .collect::<Vec<u8>>(),
                )
            })
            .collect();
        let x_rows = if m.x_per_slot { k } else { 1 };
        let x = rng.activations(x_rows * cols);
        let xt = Tensor::<2>::from_data(TensorData::new(x.clone(), [x_rows, cols]), &g.dev);
        let xh = handle_f(&xt);
        let out = g.client.empty(4 * k * rows);
        let work = Work::bytes(k * eb);
        let refk = reference(g, fmt);
        let mut bg = c.benchmark_group(&group);
        let want = refk.as_ref().ok().map(|mv| {
            mv.launch_id(
                &g.client,
                &bank_h,
                &xh,
                &out,
                &ids_h[0],
                rows,
                cols,
                m.experts,
                k,
                1,
                m.x_per_slot,
            );
            read_f32(&g.client, &out)
        });
        match konyok_format(fmt) {
            Some(f) => {
                let ws: Vec<QWeight> = (0..m.experts)
                    .map(|e| qweight(f, rows, cols, bank[e * eb..(e + 1) * eb].to_vec(), &g.dev))
                    .collect();
                let xs: Vec<Tensor<2>> = (0..x_rows)
                    .map(|j| {
                        Tensor::<2>::from_data(
                            TensorData::new(x[j * cols..(j + 1) * cols].to_vec(), [1, cols]),
                            &g.dev,
                        )
                    })
                    .collect();
                let call = |r: &[usize]| -> Vec<Tensor<2>> {
                    r.iter()
                        .enumerate()
                        .map(|(j, &e)| {
                            CubeQMatmul
                                .matmul_with(
                                    &ws[e],
                                    xs[j % x_rows].clone(),
                                    &g.ctx,
                                    GemvKernel::Auto,
                                )
                                .unwrap()
                        })
                        .collect()
                };
                warm(&g.dev, 3, |i| drop(call(&rs[i as usize % rs.len()])));
                if let Some(want) = &want {
                    let got: Vec<f32> = call(&rs[0])
                        .into_iter()
                        .flat_map(|t| t.try_to_vec_as::<f32>().unwrap())
                        .collect();
                    set_error(&group, &case, "konyok-loop", rel_err(&got, want));
                }
                bench(&mut bg, &group, &case, "konyok-loop", work, &g.dev, |i| {
                    drop(call(&rs[i as usize % rs.len()]))
                });
            }
            None => not_available(&group, &case, "konyok-loop", NO_HH),
        }
        match &refk {
            Ok(mv) => {
                let mut run = |i: u64| {
                    mv.launch_id(
                        &g.client,
                        &bank_h,
                        &xh,
                        &out,
                        &ids_h[i as usize % ids_h.len()],
                        rows,
                        cols,
                        m.experts,
                        k,
                        1,
                        m.x_per_slot,
                    )
                };
                warm(&g.dev, 3, &mut run);
                bench(&mut bg, &group, &case, "ggml", work, &g.dev, run);
            }
            Err(e) => not_available(&group, &case, "ggml", e),
        }
        bg.finish();
    }
}

fn moe_gemm(c: &mut Criterion, g: &Gpu) {
    let tokens = formats::PREFILL_TOKENS;
    for m in formats::MOE_GEMM {
        let (fmt, rows, cols, k) = (m.fmt, m.shape.rows, m.shape.cols, m.k);
        let group = format!("moe-gemm/{}", fmt.ggml_name());
        let case = format!("{} t{tokens}", moe_label(m));
        if !selected(&ids(&group, &["konyok-loop", "ggml"], &case)) {
            continue;
        }
        let mut bg = c.benchmark_group(&group);
        let per = tokens * k / m.experts;
        let work = Work::flops(2.0 * (rows * cols * tokens * k) as f64);
        match konyok_format(fmt) {
            Some(f) => {
                let mut rng = Rng(seed(&case));
                let ws: Vec<QWeight> = (0..m.experts)
                    .map(|_| {
                        qweight(
                            f,
                            rows,
                            cols,
                            fmt.random_weight(&mut rng, rows, cols),
                            &g.dev,
                        )
                    })
                    .collect();
                let xs: Vec<Tensor<2>> = (0..m.experts)
                    .map(|_| {
                        Tensor::<2>::from_data(
                            TensorData::new(rng.activations(per * cols), [per, cols]),
                            &g.dev,
                        )
                    })
                    .collect();
                let call = || {
                    for (w, x) in ws.iter().zip(&xs) {
                        drop(
                            CubeQMatmul
                                .matmul_with(w, x.clone(), &g.ctx, GemvKernel::Auto)
                                .unwrap(),
                        );
                    }
                };
                warm(&g.dev, 2, |_| call());
                bench(&mut bg, &group, &case, "konyok-loop", work, &g.dev, |_| call());
            }
            None => not_available(&group, &case, "konyok-loop", NO_HH),
        }
        not_available(
            &group,
            &case,
            "ggml",
            "kernel_mul_mm_id (it needs ggml's map0 routing pass first) is not wired yet",
        );
        bg.finish();
    }
}

pub fn run() {
    let Some(g) = open() else { return };
    eprintln!(
        "konyok-quant benches on {} ({}); ggml reference source: {}",
        konyok_quant::knobs::bench::get()
            .device
            .clone()
            .unwrap_or_else(|| "metal:0".into()),
        g.client.name(),
        match ggml::mul_mv_source() {
            Ok(_) => ggml::src_root().display().to_string(),
            Err(e) => format!("unavailable ({e})"),
        }
    );
    let mut c = konyok_bench::criterion();
    gemv(&mut c, &g);
    gemm(&mut c, &g);
    gemm_kq(&mut c, &g);
    let _ = konyok_attn::cube::norm_rope_reference as fn(&_) -> _;
    let _ = konyok_bench::bandwidth::stream_read_reference as fn(&_) -> _;
    konyok_bench::kernels::run(&mut c, &g.dev, &g.client, g.msl);
    moe_gemv(&mut c, &g);
    moe_gemm(&mut c, &g);
    c.final_summary();
    konyok_bench::finish("quant");
}
