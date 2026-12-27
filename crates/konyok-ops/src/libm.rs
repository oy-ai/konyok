// SPDX-License-Identifier: Apache-2.0
// Portions Copyright (c) 2018-2023, Arm Limited (Arm Optimized Routines, MIT OR Apache-2.0 WITH LLVM-exception; see NOTICE)

//! A glibc-identical single-precision libm, so the L2 (`GgmlCpu`) path returns the x86 oracle's
//! bits on every OS.
//!
//! The pinned oracle is llama.cpp-hh on x86-64 Linux, i.e. **glibc's** `expf`/`logf`/`powf`/`sinf`/
//! `cosf`. `f32::exp` and friends resolve to the *host* libm: glibc on linux-gnu (equal by
//! construction), but Apple's libsystem_m on macOS, the MSVC CRT on Windows — different
//! implementations that differ in the last bit for a good fraction of inputs. `docs/mac-bringup.md`
//! §5 measured the effect: max |Δlogit| 0.2497 and greedy-32 9/10 against the x86 goldens.
//!
//! This module reimplements glibc's algorithms in pure Rust so the result is a function of the
//! input alone. glibc's `expf`, `exp2f`, `logf`, `log2f`, `powf`, `sinf`, `cosf` and `sincosf` come
//! from **Arm Optimized Routines** (`math/` in `ARM-software/optimized-routines`), which glibc
//! imports verbatim into `sysdeps/ieee754/flt-32/`; the x86-64 multiarch FMA ifunc variants
//! (`e_expf-fma.c` & co.) differ only in how the polynomial is contracted, which — as
//! `libm_fingerprint` shows — does not change a single f32 result bit.
//!
//! # Attribution
//!
//! The algorithms, polynomial coefficients and tables below are transcribed from Arm Optimized
//! Routines, `math/expf.c` and `math/exp2f_data.c`, `math/logf.c` and `math/logf_data.c`, and `math/scalar/{sinf,cosf}.c`, `sincosf.h`,
//! `sincosf_data.c`:
//!
//! > Arm Optimized Routines
//! > Copyright (c) 2018-2023, Arm Limited.
//! > SPDX-License-Identifier: MIT OR Apache-2.0 WITH LLVM-exception
//!
//! The same code is in glibc (`sysdeps/ieee754/flt-32/e_expf.c`, `math/exp2f_data.c`) under
//! LGPL-2.1-or-later. Only the *algorithm* is reused here; this is an independent Rust
//! transcription, distributed under this crate's licence.
//!
//! # What is implemented, and what is not
//!
//! `expf` is bit-identical to glibc on this Mac (`libm_fingerprint --check`: `expf`
//! `4d81782c936f1cd6`, `sigmoidf` `f93f0c3f28ca9956`), and so is `sigmoidf`. So are `sinf` and `cosf`
//! (the `sinf`/`cosf` fingerprints, and the fork's `ggml_rope_multi` dump bit for bit where this
//! Mac's libm misses five values). So are `logf` and `softplusf` (wired into the GDN host reference,
//! whose fork goldens need glibc's bits). `powf` is **not yet** implemented — see the note at
//! the bottom of this file.
//!
//! # Why the L2 call sites are not wired to this module yet
//!
//! Wiring them is 8 one-line edits (`konyok-ops::reference::{silu_one, sigmoid_one, softmax_rows}`, the
//! `vec_soft_max` tail, `konyok-attn::ggml_cpu`'s five online-softmax exponentials; `konyok-gdn::ggml::{sigmoid,
//! softplus}` and the GDN host reference are wired, since 2026-12-18: their fork goldens need
//! glibc's bits) and each of them is strictly more faithful: against `golden/ops/ggml_ops.bin` (the
//! fork's CPU build on x86-64 glibc) `sigmoid` goes from 110/111 to **111/111 bit-exact**, and
//! `soft_max37`/`soft_max256`/`silu` are already 111/111, 512/512, 111/111.
//!
//! But the gate's L2 ratchet has **no slack** on the CPU path, and `max |Δlogit|` over 10 prompts ×
//! 32 positions is a maximum over a chaotic trajectory: a ≤1-ulp change in one exponential
//! amplifies into a different logit many positions later. Wiring `expf` alone measured
//! `max 0.2497 → 0.3481, flips 0 → 1` while the *mean* improved (`0.012324 → 0.011588`) and greedy
//! stayed 9/10. So the wiring has to land together with `logf`/`powf`/`sinf`/`cosf`, when the CPU
//! path stops being a perturbation of the oracle and becomes the oracle. Until then this module is
//! used only by `examples/libm_fingerprint.rs` and `tests/libm_glibc.rs`.

/// glibc's `expf`: `2^(k/N) · exp(r)` with `N = 32`, `k = round(x·N/ln2)`, `r = x·N/ln2 − k`,
/// `|r| ≤ 1/2`, and `exp(r)` by a degree-3 Taylor polynomial in `r` (the interval is small enough
/// that the Taylor coefficients are the minimax ones to the last bit).
///
/// The `2^(k/N)` factor is not a table lookup of `k`: the table holds the 32 values `2^(i/32)`
/// pre-biased so that `tab[i] + (k << 47)` — an *integer* addition on the bit pattern — puts `k mod
/// 32` into the low five mantissa bits and `k / 32` into the exponent field. One `f64` multiply by
/// the polynomial then rounds once to `f32`, which is what keeps the error under 0.51 ulp.
pub fn expf(x: f32) -> f32 {
    /// `1.5 · 2^52`: adding it to a double rounds the sum to an integer (`kd`), and its low 52 bits
    /// are a multiple of `2^47`, so `ki % 32` and `ki << 47` recover `k mod 32` and `k / 32`.
    const SHIFT: f64 = f64::from_bits(0x4338_0000_0000_0000);
    /// `N/ln2`.
    const INV_LN2_N: f64 = f64::from_bits(0x3ff7_1547_652b_82fe) * 32.0;
    /// `(ln2/32)^3/6`, `(ln2/32)^2/2`, `ln2/32` — `exp(r) ≈ 1 + C2·r + C1·r² + C0·r³`. Written as
    /// bits so the exact doubles are visible (and clippy's `excessive_precision` is moot).
    const C0: f64 = f64::from_bits(0x3ebc_6af8_4b91_2394);
    const C1: f64 = f64::from_bits(0x3f2e_bfce_50fa_c4f3);
    const C2: f64 = f64::from_bits(0x3f96_2e42_ff0c_52d6);
    /// `2^(i/32)`, pre-biased for the `tab[i] + (k << 47)` trick (see the doc comment).
    #[rustfmt::skip]
    const TAB: [u64; 32] = [
        0x3ff0000000000000, 0x3fefd9b0d3158574, 0x3fefb5586cf9890f, 0x3fef9301d0125b51,
        0x3fef72b83c7d517b, 0x3fef54873168b9aa, 0x3fef387a6e756238, 0x3fef1e9df51fdee1,
        0x3fef06fe0a31b715, 0x3feef1a7373aa9cb, 0x3feedea64c123422, 0x3feece086061892d,
        0x3feebfdad5362a27, 0x3feeb42b569d4f82, 0x3feeab07dd485429, 0x3feea47eb03a5585,
        0x3feea09e667f3bcd, 0x3fee9f75e8ec5f74, 0x3feea11473eb0187, 0x3feea589994cce13,
        0x3feeace5422aa0db, 0x3feeb737b0cdc5e5, 0x3feec49182a3f090, 0x3feed503b23e255d,
        0x3feee89f995ad3ad, 0x3feeff76f2fb5e47, 0x3fef199bdd85529c, 0x3fef3720dcef9069,
        0x3fef5818dcfba487, 0x3fef7c97337b9b5f, 0x3fefa4afa2a490d9, 0x3fefd0765b6e4541,
    ];
    const ABSTOP_88: u32 = 0x42b;
    const ABSTOP_INF: u32 = 0x7f8;

    let abstop = (x.to_bits() >> 20) & 0x7ff;
    if abstop >= ABSTOP_88 {
        if x.to_bits() == f32::NEG_INFINITY.to_bits() {
            return 0.0;
        }
        if abstop >= ABSTOP_INF {
            return x + x;
        }
        if x > f32::from_bits(0x42b1_7217) {
            return f32::INFINITY;
        }
        if x < -f32::from_bits(0x42cf_f1b4) {
            return 0.0;
        }
    }
    let z = INV_LN2_N * f64::from(x);
    let ki = (z + SHIFT).to_bits();
    let kd = f64::from_bits(ki) - SHIFT;
    let r = z - kd;
    let s = f64::from_bits(TAB[(ki % 32) as usize].wrapping_add(ki << 47));
    let r2 = r * r;
    let y = (C0 * r + C1) * r2 + (C2 * r + 1.0);
    (y * s) as f32
}

/// glibc's `sigmoidf` as ggml computes it (`op_sigmoid`, GDN's `g`): `1 / (1 + expf(−x))`.
pub fn sigmoidf(x: f32) -> f32 {
    1.0 / (1.0 + expf(-x))
}

/// glibc's `logf` (Arm Optimized Routines `math/logf.c`, `math/logf_data.c`; glibc's
/// `sysdeps/ieee754/flt-32/e_logf.c`): `x = 2^k z`, `log(x) = log1p(z/c − 1) + log(c) + k ln2`
/// with `c` from a 16-entry table and `log1p` by a degree-4 polynomial, evaluated with the fused
/// multiply-adds the compiled glibc uses (aarch64, and x86-64's FMA ifunc variant). Equal to Debian
/// glibc 2.36 (aarch64) on all 2^32 inputs (checked 2026-12-18) and to the x86-64 fingerprint.
#[must_use]
pub fn logf(x: f32) -> f32 {
    const T: [(u64, u64); 16] = [
        (0x3ff661ec79f8f3be, 0xbfd57bf7808caade),
        (0x3ff571ed4aaf883d, 0xbfd2bef0a7c06ddb),
        (0x3ff49539f0f010b0, 0xbfd01eae7f513a67),
        (0x3ff3c995b0b80385, 0xbfcb31d8a68224e9),
        (0x3ff30d190c8864a5, 0xbfc6574f0ac07758),
        (0x3ff25e227b0b8ea0, 0xbfc1aa2bc79c8100),
        (0x3ff1bb4a4a1a343f, 0xbfba4e76ce8c0e5e),
        (0x3ff12358f08ae5ba, 0xbfb1973c5a611ccc),
        (0x3ff0953f419900a7, 0xbfa252f438e10c1e),
        (0x3ff0000000000000, 0x0000000000000000),
        (0x3fee608cfd9a47ac, 0x3faaa5aa5df25984),
        (0x3feca4b31f026aa0, 0x3fbc5e53aa362eb4),
        (0x3feb2036576afce6, 0x3fc526e57720db08),
        (0x3fe9c2d163a1aa2d, 0x3fcbc2860d224770),
        (0x3fe886e6037841ed, 0x3fd1058bc8a07ee1),
        (0x3fe767dcf5534862, 0x3fd4043057b6ee09),
    ];
    let poly_high = f64::from_bits(0xbfd00ea348b88334);
    let poly_mid = f64::from_bits(0x3fd5575b0be00b6a);
    let poly_low = f64::from_bits(0xbfdffffef20a4123);
    let log_two = f64::from_bits(0x3fe62e42fefa39ef);
    const OFF: u32 = 0x3f33_0000;
    let mut ix = x.to_bits();
    if ix == 0x3f80_0000 {
        return 0.0;
    }
    if ix.wrapping_sub(0x0080_0000) >= 0x7f80_0000 - 0x0080_0000 {
        if ix.wrapping_mul(2) == 0 {
            return f32::NEG_INFINITY;
        }
        if ix == 0x7f80_0000 {
            return x;
        }
        if (ix & 0x8000_0000) != 0 || ix.wrapping_mul(2) >= 0xff00_0000 {
            return if x.is_nan() { x + x } else { f32::NAN };
        }
        ix = (x * f32::from_bits(0x4b00_0000)).to_bits();
        ix = ix.wrapping_sub(23 << 23);
    }
    let offset_bits = ix.wrapping_sub(OFF);
    let i = ((offset_bits >> (23 - 4)) % 16) as usize;
    let k = (offset_bits as i32) >> 23;
    let norm_bits = ix.wrapping_sub(offset_bits & 0xff80_0000);
    let (center_inverse, log_center) = (f64::from_bits(T[i].0), f64::from_bits(T[i].1));
    let z = f64::from(f32::from_bits(norm_bits));
    let r = z.mul_add(center_inverse, -1.0);
    let base = f64::from(k).mul_add(log_two, log_center);
    let square = r * r;
    let y = poly_mid.mul_add(r, poly_low);
    let y = poly_high.mul_add(square, y);
    let y = y.mul_add(square, base + r);
    y as f32
}

/// GDN's raw-gate softplus as ggml computes it: `x > 20 ? x : logf(1 + expf(x))`.
#[must_use]
pub fn softplusf(x: f32) -> f32 {
    if x > 20.0 { x } else { logf(1.0 + expf(x)) }
}

/// ggml's scalar SiLU (`ggml_silu_f32`): `x / (1 + expf(−x))`.
pub fn siluf(x: f32) -> f32 {
    x / (1.0 + expf(-x))
}

/// One of `__sincosf_table`: quadrant signs, 2/π (·2²⁴), π/2, the cosine and sine polynomials. The
/// second table negates the cosine polynomial (quadrants 2, 3 compute −cos).
struct SinCosTable {
    sign: [f64; 4],
    hpi_inv: f64,
    hpi: f64,
    c: [f64; 5],
    s: [f64; 3],
}

const SINCOS0: SinCosTable = SinCosTable {
    sign: [1.0, -1.0, -1.0, 1.0],
    hpi_inv: f64::from_bits(0x4164_5F30_6DC9_C883),
    hpi: f64::from_bits(0x3FF9_21FB_5444_2D18),
    c: [
        1.0,
        f64::from_bits(0xBFDF_FFFF_FD0C_621C),
        f64::from_bits(0x3FA5_5553_E106_8F19),
        f64::from_bits(0xBF56_C087_E89A_359D),
        f64::from_bits(0x3EF9_9343_027B_F8C3),
    ],
    s: [
        f64::from_bits(0xBFC5_5554_5995_A603),
        f64::from_bits(0x3F81_1076_0523_0BC4),
        f64::from_bits(0xBF29_94EB_3774_CF24),
    ],
};

const SINCOS1: SinCosTable = SinCosTable {
    c: [
        -SINCOS0.c[0],
        -SINCOS0.c[1],
        -SINCOS0.c[2],
        -SINCOS0.c[3],
        -SINCOS0.c[4],
    ],
    ..SINCOS0
};

/// 4/π with 192 bits, as 24 overlapping 32-bit windows 8 bits apart (`__inv_pio4`).
const INV_PIO4: [u32; 24] = [
    0xa2, 0xa2f9, 0xa2f983, 0xa2f9836e, 0xf9836e4e, 0x836e4e44, 0x6e4e4415, 0x4e441529, 0x441529fc,
    0x1529fc27, 0x29fc2757, 0xfc2757d1, 0x2757d1f5, 0x57d1f534, 0xd1f534dd, 0xf534ddc0, 0x34ddc0db,
    0xddc0db62, 0xc0db6295, 0xdb629599, 0x6295993c, 0x95993c43, 0x993c4390, 0x3c439041,
];

/// The top 12 bits of |x| (exponent and three mantissa bits): glibc's range tests.
fn abstop12(x: f32) -> u32 {
    (x.to_bits() >> 20) & 0x7ff
}

/// `sinf_poly`: the sine polynomial for even quadrant `n`, the cosine one for odd.
fn sincos_poly(x: f64, x2: f64, p: &SinCosTable, n: i32) -> f32 {
    if n & 1 == 0 {
        let x3 = x * x2;
        let s1 = p.s[1] + x2 * p.s[2];
        let x7 = x3 * x2;
        let s = x + x3 * p.s[0];
        (s + x7 * s1) as f32
    } else {
        let x4 = x2 * x2;
        let c2 = p.c[3] + x2 * p.c[4];
        let c1 = p.c[0] + x2 * p.c[1];
        let x6 = x4 * x2;
        let c = c1 + x4 * p.c[2];
        (c + x6 * c2) as f32
    }
}

/// `reduce_large`: `x mod π/2` for |x| ≥ 120 through a 32×96-bit product with 4/π; the quadrant.
fn reduce_large(xi: u32) -> (f64, i32) {
    let arr = &INV_PIO4[((xi >> 26) & 15) as usize..];
    let shift = (xi >> 23) & 7;
    let xi = ((xi & 0xff_ffff) | 0x80_0000) << shift;
    let mut res0 = u64::from(xi.wrapping_mul(arr[0]));
    let res1 = u64::from(xi) * u64::from(arr[4]);
    let res2 = u64::from(xi) * u64::from(arr[8]);
    res0 = (res2 >> 32) | (res0 << 32);
    res0 = res0.wrapping_add(res1);
    let n = res0.wrapping_add(1 << 61) >> 62;
    res0 = res0.wrapping_sub(n << 62);
    (
        res0 as i64 as f64 * f64::from_bits(0x3C19_21FB_5444_2D18),
        n as i32,
    )
}

fn sincosf_one(y: f32, cos: bool) -> f32 {
    let x = f64::from(y);
    if abstop12(y) < abstop12(f32::from_bits(0x3F49_0FDB)) {
        if abstop12(y) < abstop12(f32::from_bits(0x3980_0000)) {
            return if cos { 1.0 } else { y };
        }
        return sincos_poly(x, x * x, &SINCOS0, i32::from(cos));
    }
    let (r, n, sign) = if abstop12(y) < abstop12(120.0) {
        let t = x * SINCOS0.hpi_inv;
        let n = (t as i32).wrapping_add(0x80_0000) >> 24;
        (x - f64::from(n) * SINCOS0.hpi, n, 0)
    } else if y.is_finite() {
        let (r, n) = reduce_large(y.to_bits());
        (r, n, (y.to_bits() >> 31) as i32)
    } else {
        return f32::NAN;
    };
    let q = n.wrapping_add(sign);
    let s = SINCOS0.sign[(q & 3) as usize];
    let p = if q & 2 != 0 { &SINCOS1 } else { &SINCOS0 };
    sincos_poly(r * s, r * r, p, if cos { n ^ 1 } else { n })
}

/// glibc's `sinf` (max error 0.53 ulp; not correctly rounded, so not `(x as f64).sin() as f32`).
pub fn sinf(x: f32) -> f32 {
    sincosf_one(x, false)
}

/// glibc's `cosf` (max error 0.53 ulp; not correctly rounded, so not `(x as f64).cos() as f32`).
pub fn cosf(x: f32) -> f32 {
    sincosf_one(x, true)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn logf_special_cases() {
        assert_eq!(logf(1.0).to_bits(), 0);
        assert_eq!(logf(0.0), f32::NEG_INFINITY);
        assert_eq!(logf(f32::INFINITY), f32::INFINITY);
        assert!(logf(-1.0).is_nan() && logf(f32::NAN).is_nan());
        assert_eq!(logf(f32::from_bits(0x0000_2447)).to_bits(), 0xc2bc_48fd);
        assert_eq!(logf(f32::from_bits(0x3000_4bf2)).to_bits(), 0xc1ab_e1c9);
        assert_eq!(logf(f32::from_bits(0x4800_2c80)).to_bits(), 0x413c_8ec9);
        assert_eq!(softplusf(25.0), 25.0);
    }

    #[test]
    fn expf_special_cases() {
        assert_eq!(expf(f32::NEG_INFINITY), 0.0);
        assert_eq!(expf(f32::INFINITY), f32::INFINITY);
        assert!(expf(f32::NAN).is_nan());
        assert_eq!(expf(0.0), 1.0);
        assert_eq!(expf(-0.0), 1.0);
        assert_eq!(expf(89.0), f32::INFINITY);
        assert_eq!(expf(-104.0), 0.0);
        assert_eq!(expf(1e-30), 1.0);
        assert_eq!(
            expf(f32::from_bits(0x3380_0000)),
            f32::from_bits(0x3f80_0001)
        );
    }

    #[test]
    fn expf_is_within_glibcs_half_an_ulp() {
        let ulp = |v: f64| f64::from_bits((((v.to_bits() >> 52) & 0x7ff) - 23) << 52);
        let mut worst = 0.0f64;
        for i in 0..200_000u32 {
            let x = -104.0 + 193.0 * f64::from(i) / 199_999.0;
            let x = x as f32;
            let got = expf(x);
            let want = f64::from(x).exp();
            if !(1e-37..=3.4e38).contains(&want) {
                continue;
            }
            worst = worst.max((f64::from(got) - want).abs() / ulp(want));
        }
        assert!(worst <= 0.502, "worst {worst:.4} ulp");
    }
}
