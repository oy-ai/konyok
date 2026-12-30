// SPDX-License-Identifier: Apache-2.0

//! konyok M4-K01b / K01c (m4a 12-11): the fast GEMV skeleton within `rel 1e-4` of the f64 dot of
//! the decoded rows (`-- gemv_fast`), and the expert GEMV equal, bit for bit, to the plain exact
//! GEMV of each routed expert (`-- gemv_id`), every format, on cube-cpu; M4-K03: the cmma GEMM
//! within `rel 1e-4` of the f64 dot of the half-rounded operands (`-- gemm_cmma`).

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

konyok_backend::with_cube! {
    #[path = "it/sk_common/mod.rs"]
    mod sk_common;

    use konyok_quant::sk::gemv::SkArgs;
    use konyok_quant::sk::{self, bb_of, qk_of};
    use sk_common::*;

    const SHAPES: [(usize, usize, usize); 3] = [(1, 32, 1), (7, 3, 3), (33, 4, 8)];

    #[test]
    fn gemv_fast() {
        let dev = dev();
        for (fmt, group) in cases() {
            for (rows, nb, t) in SHAPES {
                let cols = nb * qk_of(fmt, group);
                let wb = seeded_blocks(fmt, group, rows * nb, 0xFA57 ^ u64::from(fmt) ^ (rows as u64) << 8);
                assert_eq!(wb.len(), rows * nb * bb_of(fmt, group));
                let dec = decode(fmt, group, &wb);
                let x = acts(t * cols, 91 + rows as u64);
                let a = SkArgs { fmt, group, rows: rows as u32, cols: cols as u32, t: t as u32 };
                let out = floats(vec![f32::NAN; t * rows], t, rows, &dev);
                sk::gemv::gemv_into(&a, false, &words(&wb, &dev), &ints(sk::tab_of(fmt), &dev), &floats(x.clone(), t, cols, &dev), &out).unwrap();
                let got = host(&out);
                for ti in 0..t {
                    for r in 0..rows {
                        let (wr, xr) = (&dec[r * cols..(r + 1) * cols], &x[ti * cols..(ti + 1) * cols]);
                        let want: f64 = wr.iter().zip(xr).map(|(w, x)| f64::from(*w) * f64::from(*x)).sum();
                        let scale: f64 = wr.iter().zip(xr).map(|(w, x)| (f64::from(*w) * f64::from(*x)).abs()).sum::<f64>().max(1e-30);
                        let g = f64::from(got[ti * rows + r]);
                        assert!((g - want).abs() <= 1e-4 * scale, "{} ({rows}, {cols}, {t}) out[{ti}, {r}]: {g} vs {want}", case_name(fmt, group));
                    }
                }
            }
        }
    }

    #[test]
    fn gemv_id() {
        let dev = dev();
        let (rows, nb, t, n_expert, k) = (7usize, 3usize, 3usize, 4usize, 2usize);
        let ids: Vec<i32> = vec![2, 0, 3, 3, 1, 2];
        for (fmt, group) in cases() {
            let cols = nb * qk_of(fmt, group);
            let bank = seeded_blocks(fmt, group, n_expert * rows * nb, 0x1D ^ u64::from(fmt));
            let per = rows * nb * bb_of(fmt, group);
            let x = acts(t * cols, 5);
            let a = SkArgs { fmt, group, rows: rows as u32, cols: cols as u32, t: t as u32 };
            let tab = ints(sk::tab_of(fmt), &dev);
            let xt = floats(x.clone(), t, cols, &dev);
            let out = floats(vec![f32::NAN; t * k * rows], t * k, rows, &dev);
            sk::gemv::gemv_id_into(&a, n_expert as u32, k as u32, true, &words(&bank, &dev), &tab, &xt, &ints(ids.clone(), &dev), &out).unwrap();
            let got = host(&out);
            for e in 0..n_expert {
                let w = words(&bank[e * per..(e + 1) * per], &dev);
                let one = floats(vec![f32::NAN; t * rows], t, rows, &dev);
                sk::gemv::gemv_into(&a, true, &w, &tab, &xt, &one).unwrap();
                let want = host(&one);
                for (j, &id) in ids.iter().enumerate() {
                    if id as usize != e {
                        continue;
                    }
                    let ti = j / k;
                    for r in 0..rows {
                        assert_eq!(got[j * rows + r].to_bits(), want[ti * rows + r].to_bits(), "{} expert {e} slot {j} row {r}", case_name(fmt, group));
                    }
                }
            }
        }
    }

    #[test]
    fn gemm_cmma() {
        let dev = dev();
        let h = |v: f32| half::f16::from_f32(v).to_f32();
        for (fmt, group) in cases() {
            for (rows, nb, t) in [(16usize, 4usize, 16usize), (33, 2, 21)] {
                let cols = nb * qk_of(fmt, group);
                let wb = seeded_blocks(fmt, group, rows * nb, 0xC33A ^ u64::from(fmt));
                let dec = decode(fmt, group, &wb);
                let x = acts(t * cols, 17);
                let a = SkArgs { fmt, group, rows: rows as u32, cols: cols as u32, t: t as u32 };
                let out = floats(vec![f32::NAN; t * rows], t, rows, &dev);
                sk::gemm_cmma::gemm_cmma_into(&a, &words(&wb, &dev), &ints(sk::tab_of(fmt), &dev), &floats(x.clone(), t, cols, &dev), &out).unwrap();
                let got = host(&out);
                for ti in 0..t {
                    for r in 0..rows {
                        let (wr, xr) = (&dec[r * cols..(r + 1) * cols], &x[ti * cols..(ti + 1) * cols]);
                        let want: f64 = wr.iter().zip(xr).map(|(w, x)| f64::from(h(*w)) * f64::from(h(*x))).sum();
                        let scale: f64 = wr.iter().zip(xr).map(|(w, x)| (f64::from(h(*w)) * f64::from(h(*x))).abs()).sum::<f64>().max(1e-30);
                        let g = f64::from(got[ti * rows + r]);
                        assert!((g - want).abs() <= 1e-4 * scale, "{} ({rows}, {cols}, {t}) out[{ti}, {r}]: {g} vs {want}", case_name(fmt, group));
                    }
                }
            }
        }
    }
}
