// SPDX-License-Identifier: Apache-2.0

//! The portable dequant fallback (`qmatmul_dequant`): every block format it takes, on tiny seeded
//! weights on cube-cpu, against the host reference kernel; and no such format is left to the host
//! oracle on any CubeCL backend. Tolerance: that of the block-format conformance test.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

konyok_backend::with_cube! {
    #[path = "../../konyok-quant/tests/sk_common/mod.rs"]
    mod sk_common;

    use burn::tensor::{Tensor, TensorData};
    use konyok_backend::{BackendCaps, DeviceKind};
    use konyok_core::SharedBytes;
    use konyok_ops::NumericsProfile;
    use konyok_ops::kernel::KernelCtx;
    use konyok_quant::sk::{self, qk_of};
    use konyok_quant::{QMatmulKernel, QMatmulRegistry, QWeight};
    use sk_common::*;

    const ROWS: usize = 5;
    const COLS: usize = 512;

    fn weight(fmt: u32) -> QWeight {
        let blocks = ROWS * COLS / qk_of(fmt, 0);
        QWeight {
            name: format!("w-{}", case_name(fmt, 0)),
            format: format(fmt, 0),
            rows: ROWS,
            cols: COLS,
            host: SharedBytes::from_vec(seeded_blocks(fmt, 0, blocks, 0x5eed ^ u64::from(fmt))),
            device: None,
            ternary: false,
        }
    }

    fn ctx(kind: DeviceKind) -> KernelCtx {
        KernelCtx {
            caps: BackendCaps {
                kind,
                cubecl_kernels: true,
                ..BackendCaps::default()
            },
            numerics: NumericsProfile::F32,
        }
    }

    fn fallback_formats(kernel: &dyn QMatmulKernel) -> Vec<u32> {
        sk::FORMATS
            .iter()
            .copied()
            .filter(|&fmt| fmt != sk::F_AFFINE2 && kernel.supports(format(fmt, 0)))
            .collect()
    }

    #[test]
    fn every_fallback_format_matches_the_reference() {
        if konyok_backend::BackendRegistry::get("cpu").is_none() {
            return;
        }
        let dev = dev();
        let kernel = QMatmulRegistry::require("qmatmul_dequant").unwrap();
        let reference = QMatmulRegistry::require("qmatmul_reference").unwrap();
        let ctx = ctx(DeviceKind::Cpu);
        let formats = fallback_formats(kernel);
        assert_eq!(formats.len(), 17, "every k-/i-quant and mxfp4");
        for fmt in formats {
            for tokens in [1, 9] {
                let values: Vec<f32> = (0..tokens * COLS)
                    .map(|i| ((i * 31 % 97) as f32 - 48.0) / 50.0)
                    .collect();
                let x = || Tensor::<2>::from_data(TensorData::new(values.clone(), [tokens, COLS]), &dev);
                let host = |t: Tensor<2>| t.into_data().try_into_vec_as::<f32>().unwrap();
                let prepared = kernel.prepare(weight(fmt), &dev).unwrap();
                let got = host(kernel.matmul(&prepared, x(), &ctx).unwrap());
                let want = host(reference.matmul(&weight(fmt), x(), &ctx).unwrap());
                let dense = konyok_quant::dense::decode_dense(&weight(fmt)).unwrap();
                assert_eq!(got.len(), want.len());
                let rounding = f64::from(f32::EPSILON) * (COLS as f64).sqrt();
                for (i, (g, r)) in got.iter().zip(&want).enumerate() {
                    let (t, row) = (i / ROWS, i % ROWS);
                    let mag: f64 = (0..COLS)
                        .map(|c| f64::from((dense[row * COLS + c] * values[t * COLS + c]).abs()))
                        .sum();
                    let tol = 1e-6 + 1e-5 * f64::from(r.abs()) + rounding * mag;
                    let d = f64::from((g - r).abs());
                    assert!(
                        d <= tol,
                        "{} x{tokens} [{i}]: {g:e} vs reference {r:e}",
                        case_name(fmt, 0)
                    );
                }
            }
        }
    }

    #[test]
    fn no_fallback_format_is_left_to_the_host_oracle() {
        link();
        let kernel = QMatmulRegistry::require("qmatmul_dequant").unwrap();
        for kind in [DeviceKind::Cuda, DeviceKind::Vulkan, DeviceKind::Cpu, DeviceKind::Metal] {
            for fmt in fallback_formats(kernel) {
                let candidates = QMatmulRegistry::all()
                    .into_iter()
                    .filter(|k| k.supports(format(fmt, 0)))
                    .collect();
                let chosen: &dyn QMatmulKernel =
                    konyok_ops::select(candidates, &ctx(kind), None).unwrap();
                assert_ne!(chosen.id(), "qmatmul_reference", "{} {kind:?}", case_name(fmt, 0));
            }
        }
    }
}
