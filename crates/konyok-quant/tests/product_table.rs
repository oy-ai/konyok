// SPDX-License-Identifier: Apache-2.0

//! Products of the weights we load, as a model makes them: the kernel `konyok_ops::select` picks on
//! the device in the default `F32` profile, after that kernel's own `prepare`, against exact sums
//! on the host. Without the `GgmlCpu` profile no other test covers what users run by default.
//!
//! Every cell is the largest `|got - exact| / (|w| * |x|)` over its products. The limits are set
//! without looking at the device: they come from what the host (`flex`) reaches on the same numbers.
//! * Up to `GEMV_MAX_TOKENS` rows a product claims f32: four times the host kernel's own distance.
//! * Longer prompts are rounded on Metal: half weights and half activations, or both sides to int8
//!   for a ternary weight. Twice the distance of a host sum that rounds the same way.
//!
//! Run: `cargo test -p konyok-quant --features konyok-backend/metal --test product_table -- --nocapture`

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

konyok_backend::with_cube! {
    #[path = "sk_common/mod.rs"]
    mod sk_common;

    use burn::tensor::{Device, Tensor, TensorData};
    use half::f16;
    use konyok_core::SharedBytes;
    use konyok_ops::{KernelCtx, NumericsProfile};
    use konyok_quant::cube::kernels::GEMV_MAX_TOKENS;
    use konyok_quant::sk::{self, bb_of};
    use konyok_quant::{BlockCodec, QMatmulKernel, QMatmulRegistry, QWeight, row_bytes};
    use sk_common::{acts, decode, format, link, seeded_blocks};

    /// Weight rows of every cell.
    const ROWS: usize = 64;
    /// Rows of input per call: one, a short call, the last GEMV, and two prompt GEMMs.
    const TOKENS: [usize; 5] = [1, 3, 8, 24, 64];
    /// f32 rounding of a sum that the host kernel happens to hit exactly.
    const F32_FLOOR: f64 = 1.0e-6;

    /// The 2-bit codes a made-up weight uses.
    #[derive(Clone, Copy, PartialEq)]
    enum Codes {
        All,
        Ternary,
    }

    fn weight(fmt: u32, group: u32, cols: usize, codes: Codes) -> QWeight {
        let quant = format(fmt, group);
        let bytes = row_bytes(quant, cols).unwrap() * ROWS;
        let block = bb_of(fmt, group);
        let mut packed = seeded_blocks(fmt, group, bytes / block, 0x7ab1e ^ cols as u64);
        if codes == Codes::Ternary {
            for codes in packed.chunks_exact_mut(block).flat_map(|block| &mut block[2..]) {
                let both = *codes & (*codes >> 1) & 0x55;
                *codes &= !both;
            }
        }
        QWeight {
            name: format!("{} x {cols}", quant.id()),
            format: quant,
            rows: ROWS,
            cols,
            host: SharedBytes::from_vec(packed),
            device: None,
            ternary: false,
        }
    }

    /// A device with the context a model gets on it by default.
    struct Place {
        device: Device,
        ctx: KernelCtx,
    }

    fn place(spec: &str) -> Place {
        let (device, caps) = konyok_backend::open_with_caps(&spec.parse().unwrap()).unwrap();
        Place { device, ctx: KernelCtx { caps, numerics: NumericsProfile::F32 } }
    }

    /// The GPU of this build. The CubeCL CPU runtime is no target of these products: its default
    /// profile is not the one users run there.
    fn gpu() -> Option<Place> {
        link();
        let (name, _) = konyok_kernel::devices().into_iter().find(|(name, _)| name != "cpu")?;
        Some(place(&name))
    }

    /// The kernel a model would run `w` on, and `w` prepared by it.
    fn loaded(w: QWeight, place: &Place) -> (&'static dyn QMatmulKernel, QWeight, Option<Tensor<2>>) {
        let candidates = QMatmulRegistry::all().into_iter().filter(|kernel| kernel.supports(w.format)).collect();
        let kernel = konyok_ops::select(candidates, &place.ctx, None).unwrap();
        let w = kernel.prepare(w, &place.device).unwrap();
        let prepared = kernel.prepare_device(&w, &place.device).unwrap();
        (kernel, w, prepared)
    }

    fn product(w: QWeight, x: &[f32], tokens: usize, place: &Place) -> (String, Vec<f64>) {
        let (kernel, w, prepared) = loaded(w, place);
        let x = Tensor::<2>::from_data(TensorData::new(x.to_vec(), [tokens, w.cols]), &place.device);
        let out = kernel.matmul_prepared(&w, prepared.as_ref(), x, &place.ctx).unwrap();
        let out = out.try_to_vec_as::<f32>().unwrap();
        (kernel.id().to_owned(), out.into_iter().map(f64::from).collect())
    }

    fn norms(values: &[f64], cols: usize) -> Vec<f64> {
        values.chunks(cols).map(|row| row.iter().map(|v| v * v).sum::<f64>().sqrt()).collect()
    }

    /// `[tokens, ROWS]` exact sums.
    fn sums(w: &[f64], x: &[f64], cols: usize) -> Vec<f64> {
        x.chunks(cols)
            .flat_map(|token| w.chunks(cols).map(move |row| row.iter().zip(token).map(|(a, b)| a * b).sum::<f64>()))
            .collect()
    }

    /// Each row of `values` as int8 codes of its own peak, `round(v * 127 / peak)`, and back.
    fn as_int8(values: &[f64], cols: usize) -> Vec<f64> {
        let row = |row: &[f64]| {
            let step = row.iter().fold(0f64, |peak, v| peak.max(v.abs())) / 127.0;
            row.iter().map(|v| if step > 0.0 { (v / step).round() * step } else { 0.0 }).collect::<Vec<_>>()
        };
        values.chunks(cols).flat_map(row).collect()
    }

    fn as_half(values: &[f64]) -> Vec<f64> {
        values.iter().map(|&v| f64::from(f16::from_f64(v).to_f32())).collect()
    }

    /// The cells of one format; returns those over their limit.
    fn table(fmt: u32, group: u32, codes: Codes, widths: &[usize]) -> Vec<String> {
        let Some(gpu) = gpu() else {
            eprintln!("skipped: no GPU in this build");
            return Vec::new();
        };
        let host = place("flex");
        let longest = TOKENS[TOKENS.len() - 1];
        let mut wrong = Vec::new();
        for &cols in widths {
            let w = weight(fmt, group, cols, codes);
            let x = acts(longest * cols, 11);
            let dense: Vec<f64> = decode(fmt, group, w.host.as_slice()).into_iter().map(f64::from).collect();
            let wide: Vec<f64> = x.iter().copied().map(f64::from).collect();
            let exact = sums(&dense, &wide, cols);
            let (weight_norm, input_norm) = (norms(&dense, cols), norms(&wide, cols));
            let distance = |got: &[f64]| {
                let relative = |(at, got): (usize, &f64)| {
                    (got - exact[at]).abs() / (weight_norm[at % ROWS] * input_norm[at / ROWS]).max(f64::MIN_POSITIVE)
                };
                got.iter().enumerate().map(relative).fold(0f64, |far, d| if d <= far { far } else { d.max(far) })
            };
            let host_f32 = distance(&product(w.clone(), &x, longest, &host).1);
            let affine = matches!(w.format.codec(), BlockCodec::Affine2Bit { .. });
            let rounded = if affine && codes == Codes::Ternary {
                sums(&as_int8(&dense, cols), &as_int8(&wide, cols), cols)
            } else {
                sums(&as_half(&dense), &as_half(&wide), cols)
            };
            let host_rounded = distance(&rounded);
            for tokens in TOKENS {
                let limit = if tokens <= GEMV_MAX_TOKENS {
                    (4.0 * host_f32).max(F32_FLOOR)
                } else {
                    (2.0 * host_rounded).max(F32_FLOOR)
                };
                let (kernel, got) = product(w.clone(), &x[..tokens * cols], tokens, &gpu);
                let far = distance(&got);
                let ok = got.iter().all(|v| v.is_finite()) && far <= limit;
                let line = format!(
                    "{:<10} {:<8} {cols:>6} {tokens:>3}  flex {host_f32:.1e}  rounded {host_rounded:.1e}  \
                     limit {limit:.1e}  got {far:.1e}  {} {kernel}",
                    w.format.id(),
                    if !affine { "" } else if codes == Codes::All { "code 3" } else { "ternary" },
                    if ok { "ok   " } else { "WRONG" },
                );
                eprintln!("{line}");
                if !ok {
                    wrong.push(line);
                }
            }
        }
        wrong
    }

    fn check(fmt: u32, group: u32, codes: Codes, widths: &[usize]) {
        let wrong = table(fmt, group, codes, widths);
        assert!(wrong.is_empty(), "{} cells over their limit:\n{}", wrong.len(), wrong.join("\n"));
    }

    macro_rules! products {
        ($($name:ident = $fmt:expr, $group:expr, $codes:expr, $widths:expr;)+) => {
            $(
                #[test]
                fn $name() {
                    check($fmt, $group, $codes, &$widths);
                }
            )+
        };
    }

    products! {
        upstream_blocks_with_code_three = sk::F_AFFINE2, 64, Codes::All, [128, 256, 5120, 6144, 17408];
        upstream_blocks_ternary = sk::F_AFFINE2, 64, Codes::Ternary, [128, 256, 5120, 6144, 17408];
        prism_blocks_with_code_three = sk::F_AFFINE2, 128, Codes::All, [128, 256, 5120, 6144, 17408];
        prism_blocks_ternary = sk::F_AFFINE2, 128, Codes::Ternary, [128, 256, 5120, 6144, 17408];
    }
}
