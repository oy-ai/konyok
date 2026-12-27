// SPDX-License-Identifier: Apache-2.0

//! Scalar emulation of ggml's CPU `vec_dot` for every M1 weight codec — the `GgmlCpu` oracle, bit for
//! bit (verified against dumps of the fork's own CPU build in the L2 golden configuration,
//! `golden/quant/ggml-vecdot-pinned.bin`; the `GGML_NATIVE=ON` build's dumps,
//! `golden/quant/ggml-vecdot.bin`, differ only in the 2-bit dots' contraction, see [`Contraction`]).
//!
//! `ggml_compute_forward_mul_mat` computes each output element as
//! `vec_dot(K, W[row], from_float(vec_dot_type)(x[token]))` over the whole row (`nrc = 1` on x86).
//! What is emulated (llama.cpp-hh, x86-64 build with AVX2 + FMA + F16C, no AVX-512/VNNI — the build
//! box; `GGML_LLAMAFILE=OFF`), and the float order each one fixes:
//!
//! * **Affine2Bit{group}** × Q8_0 (`ggml_vec_dot_q2_0_q8_0_generic`, x86 `ggml_vec_dot_pq2_0_q8_0`
//!   non-VNNI path — identical structure): per weight block `i`,
//!   `sumi = 0; for k in sub-blocks: sumi += d1[k] · isum[k]; sumf += d0 · sumi` where `isum` is the
//!   exact integer dot of `(code − 1)` with the activation codes. Both `+= a·b` are loop-carried
//!   accumulation chains: gcc 13 with `-mtune=generic` (the pinned golden build) leaves them
//!   unfused (generic tuning avoids FMA chains), `-march=native` on the build box fuses them
//!   (`fma(d1, isum, sumi)`, `fma(d0, sumi, sumf)`).
//!   (The AVX-512-VNNI build repacks PQ2_0 4×8 and sums `sumi · d0 · d1` per sub-block instead: a
//!   different oracle, not emulated; the golden header records the build.)
//! * **SymInt8{32}** × Q8_0 (x86 AVX2 `ggml_vec_dot_q8_0_q8_0`): 8 float lanes, lane `l` of block `b`
//!   gets `fma(dx·dy, Σ_{j<4} x[4l+j]·y[4l+j], acc[l])`, then `hsum_float_8`:
//!   `((a0+a4)+(a2+a6)) + ((a1+a5)+(a3+a7))`. The `maddubs` pair sums saturate to i16 (only reachable
//!   with weight code −128; emulated).
//! * **Plain F16** (activation rounded to F16) and **Plain F32** (`ggml_vec_dot_f16` / `_f32`,
//!   `GGML_F32x8` with 4 accumulators of 8 lanes over 32-element steps, `fma(x, y, acc)`, reduce
//!   `GGML_F32x8_REDUCE`: `acc0+=acc2, acc1+=acc3, acc0+=acc1`, then `(l0+l4)` …, `hadd`, `hadd`:
//!   `((t0+t1)+(t2+t3))`); leftovers after the last full step: F16 in f64 (`ggml_float`) of the f32
//!   product; F32 in f32 as gcc 13 vectorised it (unfused products added in order, the last
//!   `rem % 4` as scalar FMAs — read from the object code).
//! * **Plain BF16** (activation rounded to BF16, x86 AVX2 `ggml_vec_dot_bf16`): 4 accumulators,
//!   `c = c + x·y` (contracted to FMA), `c1 = (c1+c3)+(c2+c4)`, then `(g0+g2)+(g1+g3)` of
//!   `hi+lo`; leftovers in f64.

use crate::act::{Q8Block, QK8, quantize_q8_0_x86, round_bf16, round_f16};
use crate::{BlockCodec, QuantFormat};
use half::{bf16, f16};
use konyok_core::{DType, Error, Result};

/// Whether each `a += b·c` site of the oracle is contracted into an FMA. Fixed by the dump tests
/// (`tests::contraction_matches_the_oracle`) — the production value is [`GGML_CPU_ORACLE`] =
/// [`GGML_X86_PINNED`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Contraction {
    /// `sumi += d1 · isum` and `sumf += d0 · sumi` in the 2-bit dots.
    pub affine: bool,
    /// `c = c + x·y` in the BF16 AVX2 dot.
    pub bf16: bool,
    /// `sumf += x·y` in the F32 dot's leftover loop (gcc fuses only the scalar remainder, see
    /// [`dot_f32`]).
    pub f32_tail: bool,
}

/// The llama.cpp-hh x86 build with `GGML_NATIVE=ON` (gcc 13, `-march=native` on the i9-10900KF):
/// every site contracted (`golden/quant/ggml-vecdot.bin`).
pub const GGML_X86_GCC: Contraction = Contraction {
    affine: true,
    bf16: true,
    f32_tail: true,
};

/// The L2 golden build (`tools/llamacpp-ref` `cpu-avx2`: gcc 13, `-march=x86-64 -mtune=generic`,
/// AVX2/FMA/F16C): generic tuning avoids FMA *chains*, so the 2-bit dots' accumulations stay
/// unfused; the F32 leftover FMAs (not a chain) are fused; the BF16 site is unobservable (a product
/// of two bf16 values is exact in f32) and kept fused (`golden/quant/ggml-vecdot-pinned.bin`).
pub const GGML_X86_PINNED: Contraction = Contraction {
    affine: false,
    bf16: true,
    f32_tail: true,
};

/// What the `GgmlCpu` profile emulates: the L2 golden build.
pub const GGML_CPU_ORACLE: Contraction = GGML_X86_PINNED;

#[inline]
fn madd(c: bool, a: f32, b: f32, acc: f32) -> f32 {
    if c { a.mul_add(b, acc) } else { acc + a * b }
}

/// An activation row rounded to a weight format's ggml CPU `vec_dot_type`.
#[derive(Debug, Clone, PartialEq)]
pub enum ActRow {
    /// Q8_0 blocks (block-quantised weights).
    Q8(Vec<Q8Block>),
    F16(Vec<f16>),
    BF16(Vec<bf16>),
    /// No rounding (F32 weights).
    F32(Vec<f32>),
}

impl ActRow {
    /// Number of activation values.
    pub fn len(&self) -> usize {
        match self {
            ActRow::Q8(b) => b.len() * QK8,
            ActRow::F16(v) => v.len(),
            ActRow::BF16(v) => v.len(),
            ActRow::F32(v) => v.len(),
        }
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

/// The ggml CPU dot family a format belongs to, or why it has none.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CpuDot {
    /// 2-bit affine codes × Q8_0, `group` values per weight scale (a multiple of 32).
    Affine2Bit {
        group: usize,
    },
    /// Q8_0 × Q8_0.
    SymInt8,
    F16,
    BF16,
    F32,
}

impl CpuDot {
    /// The dot family for a weight format, `Unsupported` for codecs ggml's CPU path is not emulated
    /// for (opaque formats, groups not a multiple of 32).
    pub fn of(fmt: &dyn QuantFormat) -> Result<CpuDot> {
        match fmt.codec() {
            BlockCodec::Affine2Bit { group } if group > 0 && group.is_multiple_of(QK8) => {
                Ok(CpuDot::Affine2Bit { group })
            }
            BlockCodec::SymInt8 { group: 32 } => Ok(CpuDot::SymInt8),
            BlockCodec::Plain(DType::F16) => Ok(CpuDot::F16),
            BlockCodec::Plain(DType::BF16) => Ok(CpuDot::BF16),
            BlockCodec::Plain(DType::F32) => Ok(CpuDot::F32),
            other => Err(Error::Unsupported(format!(
                "{}: no ggml CPU dot emulation for codec {other:?}",
                fmt.id()
            ))),
        }
    }

    /// Activation values per dot block (the K granularity the format needs).
    pub fn k_multiple(self) -> usize {
        match self {
            CpuDot::Affine2Bit { group } => group,
            CpuDot::SymInt8 => QK8,
            CpuDot::F16 | CpuDot::BF16 | CpuDot::F32 => 1,
        }
    }

    /// Round one activation row (`x.len()` must be a multiple of [`Self::k_multiple`]).
    pub fn quantize(self, x: &[f32]) -> Result<ActRow> {
        if !x.len().is_multiple_of(self.k_multiple()) {
            return Err(Error::InvalidInput(format!(
                "activation of {} values is not a multiple of {}",
                x.len(),
                self.k_multiple()
            )));
        }
        Ok(match self {
            CpuDot::Affine2Bit { .. } | CpuDot::SymInt8 => ActRow::Q8(quantize_q8_0_x86(x)),
            CpuDot::F16 => ActRow::F16(round_f16(x)),
            CpuDot::BF16 => ActRow::BF16(round_bf16(x)),
            CpuDot::F32 => ActRow::F32(x.to_vec()),
        })
    }

    /// Bytes of one weight row of `k` values.
    pub fn row_bytes(self, k: usize) -> usize {
        match self {
            CpuDot::Affine2Bit { group } => k / group * (2 + group / 4),
            CpuDot::SymInt8 => k / QK8 * 34,
            CpuDot::F16 | CpuDot::BF16 => k * 2,
            CpuDot::F32 => k * 4,
        }
    }

    /// The scalar oracle: `vec_dot(K, w, act)` exactly as ggml computes it.
    pub fn dot(self, w: &[u8], act: &ActRow) -> Result<f32> {
        self.dot_with(w, act, GGML_CPU_ORACLE)
    }

    /// [`Self::dot`] with an explicit contraction choice (tests).
    pub fn dot_with(self, w: &[u8], act: &ActRow, c: Contraction) -> Result<f32> {
        let k = act.len();
        if w.len() != self.row_bytes(k) || !k.is_multiple_of(self.k_multiple()) {
            return Err(Error::InvalidInput(format!(
                "dot: weight row of {} bytes for {k} activations ({self:?})",
                w.len()
            )));
        }
        match (self, act) {
            (CpuDot::Affine2Bit { group }, ActRow::Q8(a)) => Ok(dot_affine2(group, w, a, c)),
            (CpuDot::SymInt8, ActRow::Q8(a)) => Ok(dot_q8_0(w, a)),
            (CpuDot::F16, ActRow::F16(a)) => Ok(dot_f16(w, a)),
            (CpuDot::BF16, ActRow::BF16(a)) => Ok(dot_bf16(w, a, c)),
            (CpuDot::F32, ActRow::F32(a)) => Ok(dot_f32(w, a, c)),
            _ => Err(Error::InvalidInput(format!(
                "dot: activation kind does not match {self:?}"
            ))),
        }
    }
}

fn f16_le(b: &[u8], i: usize) -> f32 {
    f16::from_le_bytes([b[i], b[i + 1]]).to_f32()
}

/// Exact integer dot of 32 packed 2-bit codes (8 bytes, `(code − 1)`) with 32 i8 activations.
#[inline]
pub fn isum_2bit(qs: &[u8], qy: &[i8; QK8]) -> i32 {
    let mut s = 0i32;
    for (b, &byte) in qs[..8].iter().enumerate() {
        for j in 0..4 {
            let code = i32::from((byte >> (2 * j)) & 3) - 1;
            s += code * i32::from(qy[b * 4 + j]);
        }
    }
    s
}

/// ggml `vec_dot_{q2_0,pq2_0}_q8_0` for any group that is a multiple of 32.
pub fn dot_affine2(group: usize, w: &[u8], a: &[Q8Block], c: Contraction) -> f32 {
    let bb = 2 + group / 4;
    let sub = group / QK8;
    let mut sumf = 0.0f32;
    for (i, blk) in w.chunks_exact(bb).enumerate() {
        let d0 = f16_le(blk, 0);
        let mut sumi = 0.0f32;
        for k in 0..sub {
            let y = &a[i * sub + k];
            let is = isum_2bit(&blk[2 + k * 8..], &y.qs);
            sumi = madd(c.affine, y.d, is as f32, sumi);
        }
        sumf = madd(c.affine, d0, sumi, sumf);
    }
    sumf
}

/// The 8 i32 lanes of x86 `mul_sum_i8_pairs_float` for one Q8_0 × Q8_0 block: lane `l` =
/// `Σ_{j<4} x[4l+j]·y[4l+j]` through `maddubs(|x|, sign(y, x))` (i16 saturation) and `madd(1, ·)`.
#[inline]
pub fn q8_0_lanes(x: &[u8], y: &[i8; QK8]) -> [i32; 8] {
    let mut lanes = [0i32; 8];
    for (l, lane) in lanes.iter_mut().enumerate() {
        let mut acc = 0i32;
        for p in 0..2 {
            let mut pair = 0i32;
            for h in 0..2 {
                let j = 4 * l + 2 * p + h;
                let xv = x[j] as i8;
                let ax = i32::from(xv.unsigned_abs());
                let sy = match xv.signum() {
                    0 => 0i8,
                    1 => y[j],
                    _ => y[j].wrapping_neg(),
                };
                pair += ax * i32::from(sy);
            }
            acc += pair.clamp(i32::from(i16::MIN), i32::from(i16::MAX));
        }
        *lane = acc;
    }
    lanes
}

/// `hsum_float_8` (x86 quants.c): `((a0+a4)+(a2+a6)) + ((a1+a5)+(a3+a7))`.
#[inline]
pub fn hsum_float_8(a: &[f32; 8]) -> f32 {
    let r = [a[4] + a[0], a[5] + a[1], a[6] + a[2], a[7] + a[3]];
    let s = [r[0] + r[2], r[1] + r[3]];
    s[0] + s[1]
}

/// x86 AVX2 `ggml_vec_dot_q8_0_q8_0`.
pub fn dot_q8_0(w: &[u8], a: &[Q8Block]) -> f32 {
    let mut acc = [0.0f32; 8];
    for (blk, y) in w.as_chunks::<34>().0.iter().zip(a) {
        let d = f16_le(blk, 0) * y.d;
        let lanes = q8_0_lanes(&blk[2..], &y.qs);
        for (s, &l) in acc.iter_mut().zip(&lanes) {
            *s = d.mul_add(l as f32, *s);
        }
    }
    hsum_float_8(&acc)
}

/// `GGML_F32x8_REDUCE` with 4 accumulators: `x0+=x2; x1+=x3; x0+=x1`, then `t = lo+hi`,
/// `hadd(hadd(t))[0] = (t0+t1)+(t2+t3)`.
#[inline]
pub fn f32x8_reduce(acc: [[f32; 8]; 4]) -> f32 {
    let a0: [f32; 8] = std::array::from_fn(|l| acc[0][l] + acc[2][l]);
    let a1: [f32; 8] = std::array::from_fn(|l| acc[1][l] + acc[3][l]);
    let a: [f32; 8] = std::array::from_fn(|l| a0[l] + a1[l]);
    let t: [f32; 4] = std::array::from_fn(|i| a[i] + a[i + 4]);
    (t[0] + t[1]) + (t[2] + t[3])
}

/// x86 AVX2+FMA+F16C `ggml_vec_dot_f16` (activation already rounded to f16).
pub fn dot_f16(w: &[u8], a: &[f16]) -> f32 {
    let n = a.len();
    let np = n & !31;
    let mut acc = [[0.0f32; 8]; 4];
    for i in (0..np).step_by(32) {
        for (j, accj) in acc.iter_mut().enumerate() {
            for (l, s) in accj.iter_mut().enumerate() {
                let e = i + j * 8 + l;
                *s = f16_le(w, 2 * e).mul_add(a[e].to_f32(), *s);
            }
        }
    }
    let mut sumf = f64::from(f32x8_reduce(acc));
    for (e, av) in a.iter().enumerate().skip(np) {
        sumf += f64::from(f16_le(w, 2 * e) * av.to_f32());
    }
    sumf as f32
}

fn bf16_le(b: &[u8], i: usize) -> f32 {
    bf16::from_le_bytes([b[i], b[i + 1]]).to_f32()
}

/// x86 AVX2 `ggml_vec_dot_bf16` (activation already rounded to bf16).
pub fn dot_bf16(w: &[u8], a: &[bf16], c: Contraction) -> f32 {
    let n = a.len();
    let np = n & !31;
    let mut acc = [[0.0f32; 8]; 4];
    for i in (0..np).step_by(32) {
        for (j, accj) in acc.iter_mut().enumerate() {
            for (l, s) in accj.iter_mut().enumerate() {
                let e = i + j * 8 + l;
                *s = madd(c.bf16, bf16_le(w, 2 * e), a[e].to_f32(), *s);
            }
        }
    }
    let mut sumf = 0.0f64;
    if np > 0 {
        let c1: [f32; 8] =
            std::array::from_fn(|l| (acc[0][l] + acc[2][l]) + (acc[1][l] + acc[3][l]));
        let g: [f32; 4] = std::array::from_fn(|i| c1[i + 4] + c1[i]);
        sumf += f64::from((g[0] + g[2]) + (g[1] + g[3]));
    }
    for (e, av) in a.iter().enumerate().skip(np) {
        sumf += f64::from(bf16_le(w, 2 * e) * av.to_f32());
    }
    sumf as f32
}

/// x86 AVX2+FMA `ggml_vec_dot_f32`.
pub fn dot_f32(w: &[u8], a: &[f32], c: Contraction) -> f32 {
    let n = a.len();
    let np = n & !31;
    let wv = |e: usize| f32::from_le_bytes([w[4 * e], w[4 * e + 1], w[4 * e + 2], w[4 * e + 3]]);
    let mut acc = [[0.0f32; 8]; 4];
    for i in (0..np).step_by(32) {
        for (j, accj) in acc.iter_mut().enumerate() {
            for (l, s) in accj.iter_mut().enumerate() {
                let e = i + j * 8 + l;
                *s = wv(e).mul_add(a[e], *s);
            }
        }
    }
    let mut sumf = f32x8_reduce(acc);
    let rem = n - np;
    let fused_from = n - rem % 4;
    for (e, &av) in a.iter().enumerate().skip(np) {
        sumf = madd(c.f32_tail && e >= fused_from, wv(e), av, sumf);
    }
    sumf
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::oracle::{OracleCase, load_vecdot_oracle};
    use crate::{QuantRegistry, format_for_ggml};
    use konyok_core::GgmlType;

    fn cases() -> Vec<OracleCase> {
        load_vecdot_oracle().expect("golden/quant/ggml-vecdot-pinned.bin")
    }

    /// The dot family of an oracle case. PQ2_0 (type 142) is a plugin format (konyok-format-prism) not
    /// linked into this crate's tests; its codec is `Affine2Bit { group: 128 }` (the conformance
    /// suite checks the registered plugin itself).
    fn dot_of(t: GgmlType) -> CpuDot {
        if t == GgmlType(142) {
            return CpuDot::Affine2Bit { group: 128 };
        }
        CpuDot::of(format_for_ggml(t).unwrap()).unwrap()
    }

    fn check_case(case: &OracleCase, c: Contraction) -> std::result::Result<(), String> {
        let dot = dot_of(case.wtype);
        let rb = dot.row_bytes(case.cols);
        for t in 0..case.tokens {
            let x = &case.x[t * case.cols..(t + 1) * case.cols];
            let act = dot.quantize(x).map_err(|e| e.to_string())?;
            for r in 0..case.rows {
                let got = dot
                    .dot_with(&case.w[r * rb..(r + 1) * rb], &act, c)
                    .map_err(|e| e.to_string())?;
                let want = case.y[t * case.rows + r];
                if got.to_bits() != want.to_bits() {
                    return Err(format!("{} t{t} r{r}: {got:e} vs {want:e}", case.name));
                }
            }
        }
        Ok(())
    }

    #[test]
    fn activation_rounding_matches_ggml_from_float() {
        for case in cases() {
            let dot = dot_of(case.wtype);
            for t in 0..case.tokens {
                let x = &case.x[t * case.cols..(t + 1) * case.cols];
                let bytes: Vec<u8> = match dot.quantize(x).unwrap() {
                    ActRow::Q8(b) => b.iter().flat_map(|b| b.to_q8_0_bytes()).collect(),
                    ActRow::F16(v) => v.iter().flat_map(|h| h.to_le_bytes()).collect(),
                    ActRow::BF16(v) => v.iter().flat_map(|h| h.to_le_bytes()).collect(),
                    ActRow::F32(v) => v.iter().flat_map(|h| h.to_le_bytes()).collect(),
                };
                let ab = case.act.len() / case.tokens;
                assert_eq!(
                    bytes,
                    case.act[t * ab..(t + 1) * ab],
                    "{} token {t}",
                    case.name
                );
            }
        }
    }

    /// The production contraction reproduces every pinned-build oracle output bit for bit, the
    /// native build's contraction reproduces the native build's dumps, and each choice fails the
    /// other build (so the tests really discriminate).
    #[test]
    fn contraction_matches_the_oracle() {
        let check = |all: &[OracleCase], c: Contraction| -> Vec<String> {
            all.iter()
                .filter_map(|case| check_case(case, c).err())
                .collect()
        };
        let pinned = cases();
        assert!(pinned.len() >= 33, "{} cases", pinned.len());
        let f = check(&pinned, GGML_CPU_ORACLE);
        assert!(f.is_empty(), "pinned build: {f:#?}");
        let native = crate::oracle::load_vecdot_oracle_native().expect("ggml-vecdot.bin");
        let f = check(&native, GGML_X86_GCC);
        assert!(f.is_empty(), "native build: {f:#?}");
        assert!(
            !check(&pinned, GGML_X86_GCC).is_empty(),
            "affine fusion not observable"
        );
        assert!(
            !check(&native, GGML_X86_PINNED).is_empty(),
            "affine fusion not observable"
        );
        let none = Contraction {
            affine: false,
            bf16: false,
            f32_tail: false,
        };
        assert!(
            !check(&pinned, none).is_empty(),
            "f32 tail fusion not observable"
        );
    }

    #[test]
    fn real_bonsai_tensors_are_in_the_oracle() {
        let all = cases();
        let pq = QuantRegistry::get("q2_0").unwrap().ggml_type().unwrap();
        assert_eq!(
            all.iter().filter(|c| c.name.starts_with("bonsai/")).count(),
            5
        );
        assert_eq!(
            all.iter()
                .filter(|c| c.name.starts_with("bonsai-q2_0-repack/") && c.wtype == pq)
                .count(),
            5
        );
        assert!(all.iter().filter(|c| c.name.starts_with("random/")).count() >= 20);
    }

    #[test]
    fn q8_0_lanes_saturate_like_maddubs() {
        let mut x = [0u8; 32];
        let mut y = [0i8; 32];
        x[0] = 0x80;
        x[1] = 0x80;
        y[0] = 127;
        y[1] = 127;
        assert_eq!(q8_0_lanes(&x, &y)[0], -32512);
        x[1] = 127;
        y[1] = 127;
        x[0] = 127;
        assert_eq!(q8_0_lanes(&x, &y)[0], 32258);
    }

    #[test]
    fn bad_sizes_are_errors() {
        let dot = CpuDot::Affine2Bit { group: 128 };
        assert!(dot.quantize(&[0.0; 100]).is_err());
        let act = dot.quantize(&[0.0; 128]).unwrap();
        assert!(dot.dot(&[0u8; 33], &act).is_err());
        assert!(CpuDot::F16.dot(&[0u8; 256], &act).is_err());
    }
}

/// Kani bounded proofs (`cargo kani`, nightly): the packed-block dots never panic and stay inside
/// their exact value ranges on every input the size contract allows.
#[cfg(kani)]
mod kani_proofs {
    use super::*;

    /// `isum_2bit` reads exactly 8 packed bytes: on a view of at least 8 bytes it returns the
    /// exact dot of 32 codes (`-1..=2`) with 32 i8 activations, so the sum stays inside
    /// `32 * -256..=32 * 254`.
    #[kani::proof]
    fn two_bit_code_dot_within_range() {
        let packed = kani::vec::any_vec::<u8, 10>();
        kani::assume(packed.len() >= 8);
        let codes: [i8; QK8] = kani::any();
        let sum = isum_2bit(&packed, &codes);
        assert!(sum >= -8192 && sum <= 8128);
    }

    /// `q8_0_lanes` reads 32 weight bytes and 32 activation codes: every lane is the sum of two
    /// pair products clamped to i16, so it stays inside `-65536..=65024` and never overflows.
    #[kani::proof]
    fn activation_lanes_within_pair_bounds() {
        let weights: [u8; 32] = std::array::from_fn(|_| kani::any::<u8>());
        let codes: [i8; QK8] = kani::any();
        for lane in q8_0_lanes(&weights, &codes) {
            assert!(lane >= -65536 && lane <= 65024);
        }
    }
}
