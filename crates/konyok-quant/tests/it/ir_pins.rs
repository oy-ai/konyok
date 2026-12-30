// SPDX-License-Identifier: Apache-2.0

//! The CubeCL IR of today's fast kernels, pinned per (op, format, knobs) in
//! `fixtures/ir-pins/konyok-quant.txt` ([`konyok_kernel::pin`]; `KONYOK_IR_BLESS=1` rewrites it).
//! Each kernel at its launcher's default knob set (a 1-token decode or a 128-token prefill on a
//! 32-wide-plane GPU, the default `quant` knobs) and one other set. Between the brackets: `t` a
//! tensor, `b` a buffer, `s` a scalar runtime argument.
//!

konyok_backend::with_cube! {
    use konyok_core::Result;
    use konyok_kernel::{pin, pin::Pins};
    use konyok_quant::cube::{kernels, kq_cube, kq_gemv_cube, moe_cube, plain, universal};
    use konyok_quant::sk::gemv::{GemvKnobs, gemv_fast_kernel::GemvFastKernel};
    use konyok_quant::sk::rows::{Dense, Expert};
    use konyok_quant::{for_each_fmt, sk};

    const MOE_FORMATS: [(&str, u32); 4] = [
        ("q8_0", moe_cube::FMT_Q8),
        ("q4_k", moe_cube::FMT_Q4K),
        ("q5_k", moe_cube::FMT_Q5K),
        ("q6_k", moe_cube::FMT_Q6K),
    ];
    const CODEC_KINDS: [(&str, u32); 2] =
        [("affine2", kernels::KIND_AFFINE2), ("symint8", kernels::KIND_SYMINT8)];
    const PLAIN_ELEMENTS: [(&str, u32); 3] =
        [("f32", plain::ELEM_F32), ("f16", plain::ELEM_F16), ("bf16", plain::ELEM_BF16)];

    fn gemv_cube(pins: &mut Pins) {
        for (rows, lanes, planes, splits) in [(2, 2, 1, 4), (1, 4, 2, 2)] {
            pin!(pins, "gemv", "q8_0", false, kq_gemv_cube::qgemv_q8_0::QgemvQ80 [t t t s s], nr = rows, lpb = lanes, pr = planes, ks = splits);
        }
        for (rows, lanes, planes, splits) in [(2, 8, 2, 1), (1, 4, 1, 2)] {
            pin!(pins, "gemv", "q4_k", false, kq_gemv_cube::qgemv_q4k::QgemvQ4k [t t t s s], nr = rows, lpb = lanes, pr = planes, ks = splits);
        }
        for (rows, lanes, planes, splits) in [(1, 8, 2, 1), (2, 16, 1, 2)] {
            pin!(pins, "gemv", "q5_k", false, kq_gemv_cube::qgemv_q5k::QgemvQ5k [t t t s s], nr = rows, lpb = lanes, pr = planes, ks = splits);
            pin!(pins, "gemv", "q6_k", false, kq_gemv_cube::qgemv_q6k::QgemvQ6k [t t t s s], nr = rows, lpb = lanes, pr = planes, ks = splits);
        }
        gemv_fast::<sk::Q3_K<64>>(pins, "q3_k", 0);
        gemv_fast::<sk::IQ2_XXS>(pins, "iq2_xxs", 1);
        gemv_fast::<sk::IQ2_XS>(pins, "iq2_xs", 2);
        gemv_fast::<sk::IQ2_S>(pins, "iq2_s", 3);
        gemv_fast::<sk::IQ3_XXS>(pins, "iq3_xxs", 4);
        gemv_fast::<sk::IQ3_S>(pins, "iq3_s", 5);
        gemv_fast::<sk::MXFP4>(pins, "mxfp4", 6);
        gemv_fast::<sk::Q3_K<32>>(pins, "q3_k_half", 7);
    }

    fn gemv_fast<F: sk::Fmt>(pins: &mut Pins, name: &str, fmt: u32) {
        for (rows, planes, splits, staged, flat) in [(2, 2, 1, false, false), (1, 4, 2, true, true)] {
            let knobs = GemvKnobs { rows, planes, splits, staged, flat };
            pin!(pins, "gemv", name, false, GemvFastKernel<F, Dense> [t t t t t t s s s], {fmt = fmt, nr = rows, pr = planes, ks = splits, tsh = staged, flat = flat} => (knobs));
            pin!(pins, "gemv_id", name, false, GemvFastKernel<F, Expert> [t t t t t t s s s], {fmt = fmt, nr = rows, pr = planes, ks = splits, tsh = staged, flat = flat} => (knobs));
        }
    }

    fn gemm_cmma(pins: &mut Pins) {
        for (tokens, rows, units, depth, max_planes, native) in [(1, 4, 128, 2, 4, true), (4, 2, 64, 1, 2, false)] {
            pin!(pins, "gemv_uni", "affine2", false, universal::qgemv_uni::QgemvUni [t t t s s s s], tokens = tokens, rpc = rows, units = units, depth = depth, max_planes = max_planes, hw = native);
        }
        for (side, token_blocks, row_blocks, stage, first) in [(8, 4, 4, 32, true), (16, 2, 2, 64, false)] {
            pin!(pins, "gemm_cmma_h", "affine2", false, universal::qgemm_cmma_h::QgemmCmmaH [t t t s s s s s], m = side, n = side, kf = side, bt = token_blocks, br = row_blocks, pt = 2, pr = 2, ks = stage, units = 128, vpp = 1, hw = first);
            pin!(pins, "gemm_cmma_h", "q4_k", false, kq_cube::qgemm_cmma_q4k_h::QgemmCmmaQ4kH [t t t s s s], m = side, n = side, kf = side, bt = token_blocks, br = row_blocks, pt = 2, pr = 2, ks = stage, units = 128, vpp = 1, db = !first);
        }
    }

    fn moe(pins: &mut Pins) {
        for (name, fmt) in MOE_FORMATS {
            pin!(pins, "moe_gemv", name, false, moe_cube::moe_gemv::MoeGemv [t t t t t t t t t s s s s s s s s s s], fmt = fmt, fmtg = fmt, fmts = moe_cube::FMT_NONE, mode = moe_cube::MODE_SWIGLU, rpc = 2, groups = 4, su = 1);
            pin!(pins, "moe_gemv", name, false, moe_cube::moe_gemv::MoeGemv [t t t t t t t t t s s s s s s s s s s], fmt = fmt, fmtg = moe_cube::FMT_NONE, fmts = moe_cube::FMT_Q8, mode = moe_cube::MODE_DOWN, rpc = 1, groups = 2, su = 2);
            for (shared, rows, slots) in [(moe_cube::FMT_NONE, 2, 8), (moe_cube::FMT_Q8, 4, 4)] {
                pin!(pins, "moe_gemv_down", name, false, moe_cube::moe_gemv_down_ps::MoeGemvDownPs [t t t t t t t t s s s s s s], fmt = fmt, fmts = shared, rpc = rows, ns = slots);
            }
            for (side, token_blocks, row_blocks, stage, gather, direct) in [(8, 4, 4, 32, true, false), (16, 2, 2, 64, false, true)] {
                pin!(pins, "moe_gemm_id", name, false, moe_cube::moe_gemm_id::MoeGemmId [t t t t t t t s s s s s], fmt = fmt, gather = gather, m = side, n = side, kf = side, bt = token_blocks, br = row_blocks, pt = 2, pr = 2, ks = stage, units = 128, vpp = 1, direct = direct);
            }
            for (tile, stage, tokens, vector) in [(64, 128, 4, true), (32, 64, 2, false)] {
                pin!(pins, "moe_gemm_q8", name, false, moe_cube::moe_gemm_q8::MoeGemmQ8 [t t t t t t t t t t s s s s s], fmt = fmt, gather = true, tile_t = tile, tile_r = 128, ks = stage, tm = tokens, units = 256, vec_ok = vector, pair = false);
            }
        }
        for (name, fmt) in [MOE_FORMATS[1], MOE_FORMATS[2]] {
            for (tile, tokens, pair, blocks, buffers) in [(32, 1, false, 1, 2), (16, 2, true, 2, 1)] {
                pin!(pins, "moe_gemm_q8s", name, false, moe_cube::moe_gemm_q8s::MoeGemmQ8s [t t t t t t t t t s s s s s], fmt = fmt, gather = true, tile_t = tile, tm = tokens, pair = pair, bps = blocks, nbuf = buffers);
            }
        }
    }

    fn codec(pins: &mut Pins) {
        for (name, kind) in CODEC_KINDS {
            for (tokens, warps, mode) in [(1, 4, kernels::MODE_Q8), (8, 2, kernels::MODE_F32)] {
                pin!(pins, "gemv_mmvq", name, false, kernels::qgemv::Qgemv [t t t t t s s s s], tokens = tokens, nwarps = warps, kind = kind, mode = mode);
                pin!(pins, "gemv_plane", name, false, kernels::qgemv_plane::QgemvPlane [t t t t t s s s s], tokens = tokens, nwarps = warps, kind = kind, mode = mode);
            }
            for (token_tiles, vectors, row_tiles) in [(8, 1, 2), (2, 1, 8)] {
                pin!(pins, "gemm_q8", name, false, kernels::qgemm_q8::QgemmQ8 [t t t t s s s s s], kind = kind, tt = token_tiles, vt = vectors);
                pin!(pins, "gemm_f32", name, false, kernels::qgemm_f32::QgemmF32 [t t t s s s s s], kind = kind, tt = token_tiles, vt = vectors, tr = row_tiles);
            }
            for (direct, groups) in [(true, 2), (false, 4)] {
                pin!(pins, "gemm_f32_sg", name, false, kernels::qgemm_f32_sg::QgemmF32Sg [t t t s s s s s s], kind = kind, direct = direct, ft = 4, fr = 4, sg_t = 2, sg_r = groups);
            }
            pin!(pins, "gemm_q8_mma", name, false, kernels::qgemm_q8_mma::QgemmQ8Mma [t t t t s s s s s], kind = kind);
        }
        for (tokens, rows, plane) in [(1, 4, true), (4, 2, false)] {
            pin!(pins, "gemv_rows", "q8_0", false, kernels::qgemv_rows::QgemvRows [t t t t t s s s s], tokens = tokens, nwarps = 4, rpw = rows, plane = plane);
        }
        for (warps, swiglu, depth) in [(4, false, 0), (2, true, 2)] {
            pin!(pins, "gemv_plane_multi", "q8_0", false, kernels::qgemv_plane_q8_multi::QgemvPlaneQ8Multi [t t t t t t t s s s s s], nwarps = warps, swiglu = swiglu);
            pin!(pins, "gemv_plane_f32", "q8_0", false, kernels::qgemv_plane_q8f::QgemvPlaneQ8f [t t t s s s], tokens = 1, nwarps = warps, depth = depth);
        }
    }

    fn pairs(pins: &mut Pins) {
        for (rows, splits, planes, depth) in [(4, 4, 4, 256), (2, 2, 2, 1)] {
            pin!(pins, "gemv_pairs", "affine2", false, kernels::qgemv_pairs::QgemvPairs [t t t s s s], tokens = 1, rpw = rows, ksplit = splits, planes = planes, depth = depth);
            pin!(pins, "gemv_pairs_multi", "affine2", false, kernels::qgemv_pairs_multi::QgemvPairsMulti [t t t t t t t s s s s s s s], tokens = 1, rpw = rows, ksplit = splits, planes = planes, depth = depth + 1);
            pin!(pins, "gemv_pairs_tok", "affine2", false, kernels::qgemv_pairs_tok::QgemvPairsTok [t t t t t t t t s s s s s s s], tokens = 4, rpw = rows, ksplit = splits, planes = planes);
            pin!(pins, "gemv_pairs_plain2", "affine2", false, kernels::qgemv_pairs2_plain2::QgemvPairs2Plain2 [t t t t t t t t t t s s s s s s s s], tokens = 1, rpw = rows, ksplit = splits, planes = planes, pthreads = 128, pelem = plain::ELEM_F16);
        }
    }

    fn plain_weights(pins: &mut Pins) {
        for (name, elem) in PLAIN_ELEMENTS {
            for (tokens, threads, round, two) in [(1, 128, false, false), (4, 256, true, true)] {
                pin!(pins, "gemv_plain", name, false, plain::plain_gemv::PlainGemv<f32> [t t t t t s s s], tokens = tokens, nthreads = threads, elem = elem, round = round, two = two);
                pin!(pins, "gemv_plain_seg", name, false, plain::plain_gemv_seg::PlainGemvSeg [t t t t t s s s], tokens = tokens, nthreads = threads, elem = elem, round = round, two = two);
            }
            for (round, tile) in [(false, plain::TILE), (true, 8)] {
                pin!(pins, "gemm_plain_reg", name, true, plain::plain_gemm_reg::PlainGemmReg<f32> [t t t s s s], elem = elem, round = round);
                pin!(pins, "gemm_plain", name, true, plain::plain_gemm::PlainGemm<f32> [t t t s s s], elem = elem, round = round, tile = tile);
            }
        }
    }

    fn skeletons(pins: &mut Pins) {
        for fmt in 0..=sk::F_BF16 {
            let name = sk::name_of(fmt);
            let groups: &[u32] = if fmt == sk::F_AFFINE2 { &[64, 128] } else { &[0] };
            for &group in groups {
                for (indirect, warps) in [(false, 4), (true, 2)] {
                    for_each_fmt!(fmt, group, F => pin!(pins, "gemv_exact", name, false, sk::gemv::gemv_exact_kernel::GemvExactKernel<F> [t t t t t s s s s], {fmt = fmt, group = group}, indirect = indirect, nwarps = warps));
                }
                pin!(pins, "gemm_exact", name, false, sk::gemm_x::gemm_x_kernel::GemmXKernel [t t t t s s s], fmt = fmt, group = group);
                pin!(pins, "gemm_exact_cmma", name, false, sk::gemm_cmma::gemm_cmma_kernel::GemmCmmaKernel [t t t t s s s], fmt = fmt, group = group);
            }
        }
        for (units, per) in [(256, 1), (128, 2)] {
            pin!(pins, "moe_route", "f32", false, sk::moe_aux::moe_route::MoeRoute [t t t s s s s s], units = units, per = per);
            pin!(pins, "moe_map", "i32", false, sk::moe_aux::moe_map::MoeMap [t t t t s s], units = units);
        }
        for (gathered, shared) in [(true, false), (false, true)] {
            pin!(pins, "moe_combine", "f32", false, sk::moe_aux::moe_combine::MoeCombine [t t t t t t s s], gathered = gathered, shared = shared);
        }
        pin!(pins, "moe_swiglu", "f32", false, sk::moe_aux::moe_swiglu::MoeSwiglu [t t t s]);
    }

    #[test]
    fn ir_pins() -> Result<()> {
        let mut pins = Pins::default();
        gemv_cube(&mut pins);
        gemm_cmma(&mut pins);
        moe(&mut pins);
        codec(&mut pins);
        pairs(&mut pins);
        plain_weights(&mut pins);
        skeletons(&mut pins);
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../fixtures/ir-pins/konyok-quant.txt");
        let count = pins.check(&path)?;
        println!("{count} IR pins match {}", path.display());
        Ok(())
    }
}
