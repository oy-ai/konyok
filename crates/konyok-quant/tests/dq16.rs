// SPDX-License-Identifier: Apache-2.0

//! konyok M4-C5: accept test of the T-D tasks (M4-D01..D22): every 16-value unit of 4 seeded
//! blocks and of the ggml goldens (`plugins/konyok-format-kquant/tests/golden/<fmt>-*.bin`) decodes
//! through `sk::{ld16, dc16}` on cube-cpu to `QuantFormat::decode_block`'s values, bit for bit.
//! `-- <fmt>` selects one (`q2_0` / `pq2_0` are the affine decoder at groups 64 / 128).
//! `-- fmt_`: every method of the `Fmt` types against the same decode, and their geometry against
//! the id tables, on every cube device of the build (`KONYOK_KERNEL_DEVICES` selects).

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

konyok_backend::with_cube! {
    #[path = "it/sk_common/mod.rs"]
    mod sk_common;

    use konyok_backend::cubecl;
    use cubecl::prelude::*;
    use half::f16;
    use konyok_quant::cube::kernels::F4;
    use konyok_quant::for_each_fmt;
    use konyok_quant::sk::{self, Fmt, RAW, fmt::Grid, bb_of, dc16, ld16, qk_of};
    use sk_common::*;

    /// Unit `u` of the blocks in `w` → `out[16·u ..]`.
    #[cube(launch_unchecked)]
    fn units(w: &Tensor<i32>, tab: &Tensor<i32>, out: &mut Tensor<f32>, n: u32, #[comptime] fmt: u32, #[comptime] group: u32) {
        let u = ABSOLUTE_POS;
        if u < n as usize {
            let upb = comptime![qk_of(fmt, group) / 16];
            let bb = comptime![bb_of(fmt, group)];
            let kb = (u % upb) * 16;
            let mut raw = Array::<u32>::new(RAW);
            let mut v = Array::<f32>::new(16usize);
            ld16(w, tab, (u / upb) * bb, kb, &mut raw, 0, fmt, group);
            dc16(&raw, tab, 0, kb, &mut v, fmt, group);
            #[unroll]
            for i in 0..16usize {
                out[16 * u + i] = v[i];
            }
        }
    }

    fn check(fmt: u32, group: u32) {
        let dev = dev();
        let mut sets = vec![seeded_blocks(fmt, group, 4, 0x5eed ^ u64::from(fmt))];
        sets.extend(golden_blocks(fmt, group));
        for (si, blocks) in sets.iter().enumerate() {
            let want = decode(fmt, group, blocks);
            let n = want.len() / 16;
            let w = words(blocks, &dev);
            let tab = ints(sk::tab_of(fmt), &dev);
            let out = floats(vec![f32::NAN; 16 * n], 1, 16 * n, &dev);
            let client = out.client.clone();
            let cubes = u32::try_from(n.div_ceil(32)).unwrap();
            // SAFETY: `out` holds 16·n values and the kernel writes only `out[16·u ..]` for u < n;
            unsafe {
                units::launch_unchecked(
                &client,
                CubeCount::Static(cubes, 1, 1),
                CubeDim::new_1d(32),
                w.into_tensor_arg(),
                tab.into_tensor_arg(),
                out.clone().into_tensor_arg(),
                u32::try_from(n).unwrap(),
                fmt,
                group,
                );
            }
            let got = host(&out);
            let bad: Vec<usize> = (0..want.len()).filter(|&i| got[i].to_bits() != want[i].to_bits()).collect();
            assert!(
                bad.is_empty(),
                "{} set {si}: {} of {} values differ, first at {} ({} vs {})",
                case_name(fmt, group),
                bad.len(),
                want.len(),
                bad[0],
                got[bad[0]],
                want[bad[0]]
            );
        }
    }

    macro_rules! fmts {
        ($($f:ident = $fmt:expr, $group:expr;)+) => {
            $(
                #[test]
                fn $f() {
                    check($fmt, $group);
                }
            )+
        };
    }

    fmts! {
        q2_0 = sk::F_AFFINE2, 64;
        pq2_0 = sk::F_AFFINE2, 128;
        q8_0 = sk::F_Q8_0, 0;
        q4_k = sk::F_Q4_K, 0;
        q5_k = sk::F_Q5_K, 0;
        q6_k = sk::F_Q6_K, 0;
        q3_k = sk::F_Q3_K, 0;
        q2_k = sk::F_Q2_K, 0;
        iq2_xxs = sk::F_IQ2_XXS, 0;
        iq2_xs = sk::F_IQ2_XS, 0;
        iq2_s = sk::F_IQ2_S, 0;
        iq3_xxs = sk::F_IQ3_XXS, 0;
        iq3_s = sk::F_IQ3_S, 0;
        iq4_nl = sk::F_IQ4_NL, 0;
        iq4_xs = sk::F_IQ4_XS, 0;
        q4_0 = sk::F_Q4_0, 0;
        q4_1 = sk::F_Q4_1, 0;
        q5_0 = sk::F_Q5_0, 0;
        q5_1 = sk::F_Q5_1, 0;
        mxfp4 = sk::F_MXFP4, 0;
        f32 = sk::F_F32, 0;
        f16 = sk::F_F16, 0;
        bf16 = sk::F_BF16, 0;
    }

    /// One cube per 16-value unit `u` of `w` read as one row: `out[52·u ..]` = the values of `decode`,
    /// `d·code − m`, the staged halves, and the bits of the four `unit_packed` words.
    #[cube(launch_unchecked)]
    fn unit_methods<F: Fmt>(w: &Tensor<i32>, tab: &Tensor<i32>, out: &mut Tensor<f32>) {
        let u = CUBE_POS_X as usize;
        let block_units = comptime![F::QK / 16];
        let kb = (u % block_units) * 16;
        let mut raw = Array::<u32>::new(RAW);
        let mut v = Array::<f32>::new(16usize);
        let mut c = Array::<f32>::new(16usize);
        let mut q = Array::<u32>::new(4usize);
        let mut s = Shared::<[f16]>::new_slice(16usize);
        F::load(w, tab, u / block_units * comptime![F::BB], kb, &mut raw, 0);
        F::decode(&raw, tab, 0, kb, &mut v);
        F::unit_codes(&raw, tab, 0, kb, &mut c);
        let (d, m) = F::unit_scale(&raw, 0, kb);
        F::stage_half(&raw, tab, 0, kb, &mut s, 0);
        F::unit_packed(&raw, tab, 0, kb, &mut q);
        #[unroll]
        for i in 0..16usize {
            out[52 * u + i] = v[i];
            out[52 * u + 16 + i] = d * c[i] - m;
            out[52 * u + 32 + i] = f32::cast_from(s[i]);
        }
        #[unroll]
        for i in 0..4usize {
            out[52 * u + 48 + i] = f32::reinterpret(q[i]);
        }
    }

    /// One cube per `dot_unit` step of `w` read as one row, against the activations at `x`.
    #[cube(launch_unchecked)]
    fn step_dots<F: Fmt>(w: &Tensor<i32>, tab: &Tensor<i32>, x: &Tensor<F4>, out: &mut Tensor<f32>) {
        let u = CUBE_POS_X as usize;
        let grid = Grid::of_words(tab);
        let mut y = Array::<F4>::new(comptime![F::STEP / 4]);
        F::step_input(x, 0, u, &mut y);
        out[u] = F::dot_unit(w, &grid, 0, u, &y);
    }

    /// Q8_0 with its integer codes and a two-unit step: what a format that overrides the fast methods
    /// looks like, and the case the default `unit_packed` has a meaning for.
    struct Q8Codes;

    #[cube]
    impl Fmt for Q8Codes {
        const NAME: &'static str = "q8_0";
        const QK: usize = 32;
        const BB: usize = 34;
        const STEP: usize = 32;
        const INT_DOT: bool = true;

        fn load(w: &Tensor<i32>, tab: &Tensor<i32>, b: usize, kb: usize, raw: &mut Array<u32>, o: usize) {
            sk::Q8_0::load(w, tab, b, kb, raw, o);
        }

        fn decode(raw: &Array<u32>, tab: &Tensor<i32>, o: usize, kb: usize, v: &mut Array<f32>) {
            sk::Q8_0::decode(raw, tab, o, kb, v);
        }

        fn unit_scale(raw: &Array<u32>, o: usize, _kb: usize) -> (f32, f32) {
            (konyok_quant::cube::kernels::f16_bits_to_f32(raw[o]), 0.0f32)
        }

        fn unit_codes(raw: &Array<u32>, _tab: &Tensor<i32>, o: usize, _kb: usize, c: &mut Array<f32>) {
            #[unroll]
            for i in 0..16usize {
                let byte = (raw[o + 1 + i / 4] >> (8 * (i % 4)) as u32) & 0xFF;
                c[i] = f32::cast_from((byte ^ 0x80) as i32 - 128);
            }
        }
    }

    /// Whether `dot_unit` of a format is the default: one fma per value in order. The other steps are
    /// only held to the f64 dot of the weight, whose values they take in an order of their own.
    fn in_order(fmt: u32) -> bool {
        !matches!(
            fmt,
            sk::F_Q3_K | sk::F_IQ2_XXS | sk::F_IQ2_XS | sk::F_IQ2_S | sk::F_IQ3_XXS | sk::F_IQ3_S | sk::F_MXFP4
        )
    }

    /// The cube devices of this build; a build or a selection without one fails.
    fn cube_devices() -> Vec<(String, burn::tensor::Device)> {
        link();
        let devices = konyok_kernel::devices();
        assert!(!devices.is_empty(), "no cube device opens in this build");
        devices
    }

    /// Every method of `F` against the host decode, bit for bit. Only the scaled code `d·code − m`,
    /// which the test kernel computes itself, may differ off the CPU, and only in the sign of zero.
    fn check_methods<F: Fmt>(device: &(String, burn::tensor::Device), fmt: u32, group: u32) {
        let (spec, dev) = device;
        let name = case_name(fmt, group);
        eprintln!("{name} on {spec}");
        assert_eq!((F::QK, F::BB, F::NAME), (qk_of(fmt, group), bb_of(fmt, group), name));
        assert!(F::STEP.is_multiple_of(16) && F::QK.is_multiple_of(F::STEP), "{name}: step {}", F::STEP);
        assert!(F::BB.is_multiple_of(F::ALIGN) && F::ALIGN <= 16, "{name}: alignment {}", F::ALIGN);
        let table = F::TAB.map_or_else(|| vec![0], |table| table());
        assert_eq!(table, sk::tab_of(fmt), "{name}: grid table");
        let blocks = seeded_blocks(fmt, group, 4, 0xf0 ^ u64::from(fmt));
        let want = decode(fmt, group, &blocks);
        let (units, steps) = (want.len() / 16, want.len() / F::STEP);
        let x = acts(want.len(), 11);
        let (w, tab) = (words(&blocks, dev), ints(table, dev));
        let out = floats(vec![f32::NAN; 52 * units], 1, 52 * units, dev);
        let dots = floats(vec![f32::NAN; steps], 1, steps, dev);
        let client = out.client.clone();
        // SAFETY: cube `u` writes only its own 52 values of `out`; reads stay inside `w` (+ 2 guard words) and `tab`.
        unsafe {
            unit_methods::launch_unchecked::<F>(
                &client,
                CubeCount::Static(u32::try_from(units).unwrap(), 1, 1),
                CubeDim::new_1d(1),
                w.clone().into_tensor_arg(),
                tab.clone().into_tensor_arg(),
                out.clone().into_tensor_arg(),
            );
        }
        // SAFETY: cube `u` writes only `dots[u]`; reads stay inside `w` (+ 2 guard words), `tab` and `x`.
        unsafe {
            step_dots::launch_unchecked::<F>(
                &client,
                CubeCount::Static(u32::try_from(steps).unwrap(), 1, 1),
                CubeDim::new_1d(1),
                w.into_tensor_arg(),
                tab.into_tensor_arg(),
                floats(x.clone(), 1, want.len(), dev).into_tensor_arg(),
                dots.clone().into_tensor_arg(),
            );
        }
        let (got, dots) = (host(&out), host(&dots));
        for (i, value) in want.iter().enumerate() {
            let at = 52 * (i / 16) + i % 16;
            let half = f16::from_f32(*value).to_f32();
            assert_eq!(got[at].to_bits(), value.to_bits(), "{name}: value {i}");
            let scaled = got[at + 16];
            let zeros = spec != "cpu" && scaled == 0.0 && *value == 0.0;
            assert!(zeros || scaled.to_bits() == value.to_bits(), "{name}: scaled code of value {i}: {scaled:e}, not {value:e}");
            assert_eq!(got[at + 32].to_bits(), half.to_bits(), "{name}: staged half of value {i}");
        }
        let exact = |i: usize| f64::from(want[i]) * f64::from(x[i]);
        let (total, size) = (0..x.len()).map(exact).fold((0f64, 0f64), |(sum, size), v| (sum + v, size + v.abs()));
        let bound = x.len() as f64 * f64::from(f32::EPSILON) * size;
        let off = (dots.iter().map(|dot| f64::from(*dot)).sum::<f64>() - total).abs();
        assert!(off <= bound, "{name}: the steps add up to {total} within {bound}, off by {off}");
        for (u, dot) in dots.iter().enumerate().filter(|_| in_order(fmt)) {
            let span = u * F::STEP..(u + 1) * F::STEP;
            let sum = want[span.clone()].iter().zip(&x[span]).fold(0f32, |sum, (v, x)| v.mul_add(*x, sum));
            assert_eq!(dot.to_bits(), sum.to_bits(), "{name}: dot of step {u}");
        }
        if F::INT_DOT {
            for u in 0..units {
                let packed: Vec<u8> = (0..4).flat_map(|q| got[52 * u + 48 + q].to_bits().to_le_bytes()).collect();
                let at = u / 2 * F::BB + 2 + u % 2 * 16;
                assert_eq!(packed, blocks[at..at + 16], "{name}: int8 codes of unit {u}");
            }
        }
    }

    #[test]
    fn fmt_types_match_the_id_tables_and_the_host_decode() {
        for device in &cube_devices() {
            for (fmt, group) in cases() {
                let known = for_each_fmt!(fmt, group, F => check_methods::<F>(device, fmt, group));
                assert!(known.is_some(), "{}: no Fmt type", case_name(fmt, group));
            }
        }
        assert!(for_each_fmt!(sk::F_AFFINE2, 32, F => F::QK).is_none());
    }

    #[test]
    fn fmt_overrides_reach_the_defaults() {
        for device in &cube_devices() {
            check_methods::<Q8Codes>(device, sk::F_Q8_0, 0);
            check_methods::<sk::ByteCodes>(device, sk::F_Q8_0, 0);
            check_methods::<sk::Q3_K<32>>(device, sk::F_Q3_K, 0);
        }
    }

    #[test]
    fn every_format_has_a_case() {
        let named: Vec<u32> = cases().iter().map(|c| c.0).collect();
        for f in sk::FORMATS {
            assert!(named.contains(&f), "format {f} ({}) has no dq16 case", sk::name_of(f));
        }
    }
}
