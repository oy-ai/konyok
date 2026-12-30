// SPDX-License-Identifier: Apache-2.0

//! konyok M4-C5: the exact skeletons against their host twins, bit for bit, on cube-cpu, every
//! format × shape `(rows, cols, t)` of `SHAPES` (`-- gemv`: M4-K01, `-- gemm_x`: M4-K02), and the
//! twins against the documented order (`-- twins`: M4-K06; `konyok_quant::sk` module docs).

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

konyok_backend::with_cube! {
    #[path = "it/sk_common/mod.rs"]
    mod sk_common;

    use konyok_quant::sk::gemv::SkArgs;
    use konyok_quant::sk::{self, bb_of, order, qk_of};
    use sk_common::*;

    /// `(rows, cols in blocks, t)`: `(1, 32·qk, 1)`, `(7, 3·qk, 3)`, `(33, 4·qk, 8)`, `(17, 2·qk, 21)`.
    const SHAPES: [(usize, usize, usize); 4] = [(1, 32, 1), (7, 3, 3), (33, 4, 8), (17, 2, 21)];

    /// The documented GEMV order: virtual thread `tid` of `32·nwarps(t)` takes the 16-value units
    /// `tid, tid + 32·nwarps, ..`, one FMA per element; warp partials into 32 lanes; xor butterfly.
    fn mmvq16(w: &[f32], x: &[f32], t: usize) -> f32 {
        let nthreads = 32 * konyok_quant::cuda_emu::mmvq_nwarps(t);
        let units = x.len() / 16;
        let mut tmp = vec![0f32; nthreads];
        for (tid, acc) in tmp.iter_mut().enumerate() {
            let mut u = tid;
            while u < units {
                for e in 16 * u..16 * u + 16 {
                    *acc = w[e].mul_add(x[e], *acc);
                }
                u += nthreads;
            }
        }
        let lanes: [f32; 32] = std::array::from_fn(|l| {
            let mut v = tmp[l];
            for wp in 1..nthreads / 32 {
                v += tmp[32 * wp + l];
            }
            v
        });
        konyok_quant::act::xor_butterfly_sum(&lanes)
    }

    fn seq(w: &[f32], x: &[f32]) -> f32 {
        w.iter().zip(x).fold(0f32, |a, (w, x)| w.mul_add(*x, a))
    }

    #[test]
    fn twins() {
        for (n, t, seed) in [(16, 1, 1), (512, 1, 2), (4096, 4, 3), (4096, 5, 4), (8192, 9, 5), (48, 21, 6)] {
            let (w, x) = (acts(n, seed), acts(n, seed + 100));
            assert_eq!(order::gemv_row(&w, &x, t).to_bits(), mmvq16(&w, &x, t).to_bits(), "gemv_row k {n} t {t}");
            assert_eq!(order::gemm_row(&w, &x).to_bits(), seq(&w, &x).to_bits(), "gemm_row k {n}");
        }
    }

    /// The case's weight (`rows × cols` values), its decoded rows and the activations.
    fn case(fmt: u32, group: u32, rows: usize, nb: usize, t: usize) -> (Vec<u8>, Vec<f32>, Vec<f32>, usize) {
        let qk = qk_of(fmt, group);
        let cols = nb * qk;
        let w = seeded_blocks(fmt, group, rows * nb, 0xC0FFEE ^ u64::from(fmt) ^ (rows as u64) << 8);
        let dec = decode(fmt, group, &w);
        assert_eq!(dec.len(), rows * cols);
        (w, dec, acts(t * cols, 77 + rows as u64), cols)
    }

    fn run(kind: &str) {
        let dev = dev();
        for (fmt, group) in cases() {
            for (rows, nb, t) in SHAPES {
                let (wb, dec, x, cols) = case(fmt, group, rows, nb, t);
                assert_eq!(wb.len(), rows * nb * bb_of(fmt, group));
                let a = SkArgs { fmt, group, rows: rows as u32, cols: cols as u32, t: t as u32 };
                let out = floats(vec![f32::NAN; t * rows], t, rows, &dev);
                let (w, tab, xt) = (words(&wb, &dev), ints(sk::tab_of(fmt), &dev), floats(x.clone(), t, cols, &dev));
                match kind {
                    "gemv" => sk::gemv::gemv_into(&a, true, &w, &tab, &xt, &out).unwrap(),
                    _ => sk::gemm_x::gemm_x_into(&a, &w, &tab, &xt, &out).unwrap(),
                }
                let got = host(&out);
                for ti in 0..t {
                    for r in 0..rows {
                        let (wr, xr) = (&dec[r * cols..(r + 1) * cols], &x[ti * cols..(ti + 1) * cols]);
                        let want = if kind == "gemv" { order::gemv_row(wr, xr, t) } else { order::gemm_row(wr, xr) };
                        assert_eq!(
                            got[ti * rows + r].to_bits(),
                            want.to_bits(),
                            "{kind} {} ({rows}, {cols}, {t}) out[{ti}, {r}]: {} vs {want}",
                            case_name(fmt, group),
                            got[ti * rows + r]
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn gemv() {
        run("gemv");
    }

    #[test]
    fn gemm_x() {
        run("gemm_x");
    }
}
