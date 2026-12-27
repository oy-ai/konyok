// SPDX-License-Identifier: Apache-2.0

//! MXFP8 codec, converter and reference-matmul exactness (CPU only).

use super::*;
use crate::QWeight;
use crate::matmul::{QMatmulKernel, ReferenceQMatmul};
use burn::tensor::{Tensor, TensorData};
use konyok_core::SharedBytes;
use konyok_ops::NumericsProfile;
use konyok_ops::kernel::KernelCtx;

use konyok_kernel::Rng;

/// Uniform on `0..n`.
trait Below {
    fn below(&mut self, n: u64) -> u64;
}
impl Below for Rng {
    fn below(&mut self, n: u64) -> u64 {
        self.next_u64() % n
    }
}

/// A random finite E4M3 code (never NaN).
fn code(rng: &mut Rng) -> u8 {
    loop {
        let q = rng.below(256) as u8;
        if q & 0x7F != 0x7F {
            return q;
        }
    }
}

fn bf16_bytes(v: &[f32]) -> Vec<u8> {
    v.iter()
        .flat_map(|x| {
            let b = x.to_bits();
            assert_eq!(b & 0xFFFF, 0, "{x} is not a BF16 value");
            ((b >> 16) as u16).to_le_bytes()
        })
        .collect()
}

/// A `[rows, cols]` tensor of on-grid values (random codes, per-block scale bytes in
/// `scale_low..=scale_high`) as f32, the way an FP8-QAT checkpoint rounded to its grid stores them.
fn on_grid(rng: &mut Rng, rows: usize, cols: usize, scale_low: u8, scale_high: u8) -> Vec<f32> {
    let mut v = Vec::with_capacity(rows * cols);
    for _ in 0..rows * cols / QK {
        let e = scale_low + rng.below(u64::from(scale_high - scale_low) + 1) as u8;
        let s = e8m0_to_f32(e);
        v.extend((0..QK).map(|_| e4m3_to_f32(code(rng)) * s));
    }
    v
}

#[test]
fn e4m3_values() {
    assert_eq!(e4m3_to_f32(0x00), 0.0);
    assert!(e4m3_to_f32(0x80).is_sign_negative() && e4m3_to_f32(0x80) == 0.0);
    assert_eq!(e4m3_to_f32(0x01), 2f32.powi(-9));
    assert_eq!(e4m3_to_f32(0x07), 7.0 * 2f32.powi(-9));
    assert_eq!(e4m3_to_f32(0x08), 2f32.powi(-6));
    assert_eq!(e4m3_to_f32(0x38), 1.0);
    assert_eq!(e4m3_to_f32(0x7E), 448.0);
    assert_eq!(e4m3_to_f32(0xFE), -448.0);
    assert!(e4m3_to_f32(0x7F).is_nan() && e4m3_to_f32(0xFF).is_nan());
    for q in 0..0x7Eu8 {
        assert!(e4m3_to_f32(q) < e4m3_to_f32(q + 1), "{q:#x}");
    }
    assert_eq!(e8m0_to_f32(127), 1.0);
    assert_eq!(e8m0_to_f32(0), 2f32.powi(-127));
    assert_eq!(e8m0_to_f32(254), 2f32.powi(127));
    assert!(e8m0_to_f32(255).is_nan());
}

/// Every finite code at every scale round-trips through the exact encoder (both the bit path and
/// the f32-subnormal slow path), and a value with a fifth significant bit never encodes.
#[test]
fn every_code_round_trips_at_every_scale() {
    for x in -127..=119 {
        let s = 2f64.powi(x);
        for q in 0..=255u8 {
            if q & 0x7F == 0x7F {
                continue;
            }
            let v = (f64::from(e4m3_to_f32(q)) * s) as f32;
            assert_eq!(
                f64::from(v),
                f64::from(e4m3_to_f32(q)) * s,
                "x {x} q {q:#x}"
            );
            assert_eq!(e4m3_exact(v, x), Some(q), "x {x} q {q:#x} v {v:e}");
            let a = f64::from(e4m3_to_f32(q & 0x7F));
            if q & 0x7F != 0 && q & 0x7F != 0x7E {
                let mid = (a + f64::from(e4m3_to_f32((q & 0x7F) + 1))) / 2.0 * s;
                assert_eq!(e4m3_exact(mid as f32, x), None, "x {x} q {q:#x}");
            }
        }
        assert_eq!(e4m3_exact((480.0 * s) as f32, x), None);
        if x > -127 {
            assert_eq!(e4m3_exact((2f64.powi(-10) * s) as f32, x), None, "x {x}");
        }
    }
    assert_eq!(e4m3_exact(f32::NAN, 0), None);
    assert_eq!(e4m3_exact(f32::INFINITY, 0), None);
}

/// The scale is the smallest power of two that fits the block: a block whose largest code is in
/// (224, 448] keeps its scale byte, and every on-grid block decodes back bit for bit.
#[test]
fn exact_blocks_round_trip() {
    let mut rng = Rng(1);
    for _ in 0..20_000 {
        let e = 10 + rng.below(237) as u8;
        let mut codes = [0u8; QK];
        for q in &mut codes {
            *q = code(&mut rng);
        }
        if rng.below(4) == 0 {
            codes[rng.below(QK as u64) as usize] = 0x70 | rng.below(15) as u8;
        }
        let s = e8m0_to_f32(e);
        let v: Vec<f32> = codes.iter().map(|&q| e4m3_to_f32(q) * s).collect();
        let block = encode_block_exact(&v).expect("on-grid block");
        let mut back = [0f32; QK];
        decode_block(&block, &mut back);
        for (a, b) in v.iter().zip(&back) {
            assert_eq!(a.to_bits(), b.to_bits());
        }
        let big = codes.iter().any(|&q| e4m3_to_f32(q & 0x7F) > 224.0);
        if big {
            assert_eq!(block[0], e);
            assert_eq!(&block[1..], &codes[..]);
        }
    }
    let mut z = [0f32; QK];
    z[3] = -0.0;
    let block = encode_block_exact(&z).unwrap();
    assert_eq!(block[0], 127);
    assert_eq!(block[4], 0x80);
}

/// BF16 → MXFP8 on whole tensors: on-grid tensors repack and decode back bit for bit; one value
/// off the grid (a fifth significant bit), a NaN or an infinity anywhere refuses the whole
/// tensor and names the block.
#[test]
fn repack_is_exact_or_refused() {
    let mut rng = Rng(2);
    let (rows, cols) = (64, 3072);
    let v = on_grid(&mut rng, rows, cols, 112, 120);
    let bytes = bf16_bytes(&v);
    let packed = repack_bf16(&bytes, rows, cols).unwrap().unwrap();
    assert_eq!(packed.len(), rows * cols / 32 * 33);
    let f = QuantRegistry::get("mxfp8").unwrap();
    for r in 0..rows {
        let rb = cols / 32 * 33;
        let d = crate::decode_row(f, &packed[r * rb..(r + 1) * rb], cols).unwrap();
        for c in 0..cols {
            assert_eq!(d[c].to_bits(), v[r * cols + c].to_bits(), "[{r}, {c}]");
        }
    }
    for (bad_row, bad_col, val) in [
        (17usize, 1000usize, None),
        (0, 0, Some(f32::NAN)),
        (63, 3071, Some(f32::INFINITY)),
    ] {
        let mut w = v.clone();
        w[bad_row * cols + bad_col] = match val {
            Some(x) => x,
            None => f32::from_bits(0x3F81_0000) * 2f32.powi(-10),
        };
        let bytes = bf16_bytes(&w);
        let r = repack_bf16(&bytes, rows, cols).unwrap();
        assert_eq!(
            r,
            Err(Refused {
                row: bad_row,
                block: bad_col / 32
            })
        );
    }
    assert!(repack_bf16(&bytes, rows, cols - 1).is_err());
    assert!(repack_bf16(&bytes[2..], rows, cols).is_err());
}

/// Plain BF16 weights (8 significant bits, like Nano's GDP projections) are refused.
#[test]
fn ordinary_bf16_is_refused() {
    let mut rng = Rng(3);
    let (rows, cols) = (16, 768);
    let v: Vec<f32> = (0..rows * cols)
        .map(|_| f32::from_bits((rng.unit() * 0.05).to_bits() & 0xFFFF_0000))
        .collect();
    assert!(repack_bf16(&bf16_bytes(&v), rows, cols).unwrap().is_err());
}

/// The lossy encoders: values on the grid stay exact; others round to the nearest E4M3 value of
/// the block scale (within half a step) and never exceed the range.
#[test]
fn rounding_encoders() {
    let mut rng = Rng(4);
    let f = QuantRegistry::get("mxfp8").unwrap();
    for _ in 0..2000 {
        let v: Vec<f32> = (0..QK).map(|_| rng.unit() * 0.03).collect();
        let mut block = [0u8; BLOCK_BYTES];
        f.encode_block(&v, &mut block).unwrap();
        let mut d = [0f32; QK];
        f.decode_block(&block, &mut d).unwrap();
        let s = f64::from(e8m0_to_f32(block[0]));
        for (a, b) in v.iter().zip(&d) {
            let (a, b) = (f64::from(*a) / s, f64::from(*b) / s);
            assert!(b.abs() <= 448.0);
            let step = if a.abs() < 2f64.powi(-6) {
                2f64.powi(-9)
            } else {
                2f64.powi(a.abs().log2().floor() as i32 - 3)
            };
            assert!((a - b).abs() <= step / 2.0 + 1e-12, "{a} -> {b}");
        }
        let g: Vec<f32> = d.to_vec();
        assert_eq!(encode_block_scaled(&g, block[0]), block);
    }
    assert_eq!(encode_block_scaled(&[1.0625f32; QK], 127)[1], 0x38);
    assert_eq!(encode_block_scaled(&[1.1875f32; QK], 127)[1], 0x3A);
    assert_eq!(encode_block_scaled(&[1000f32; QK], 127)[1], 0x7E);
    assert_eq!(encode_block_scaled(&[-1000f32; QK], 127)[1], 0xFE);
}

/// Nano's QAT shapes (rows x cols of `y = x · Wᵀ`): attention q/k/v/o, indexer q, shared expert,
/// dense FFN, `mtp_linear`, and the 768-wide expert space.
pub(crate) const TINY_SHAPES: [(usize, usize); 10] = [
    (4096, 3072),
    (256, 3072),
    (3072, 4096),
    (512, 3072),
    (4096, 3072),
    (12288, 3072),
    (3072, 12288),
    (3072, 6144),
    (768, 3072),
    (3072, 768),
];

/// The reference matmul ([`ReferenceQMatmul`]: decode, f64-accumulated dot) of the repacked
/// MXFP8 weight is bit-identical to the one of its BF16 source at Nano's shapes.
#[test]
fn reference_matmul_is_bit_exact_against_bf16_at_tiny_shapes() {
    let dev = konyok_backend::open(&"flex".parse().unwrap()).unwrap();
    let ctx = KernelCtx {
        caps: konyok_backend::BackendCaps::default(),
        numerics: NumericsProfile::F32,
    };
    let mut rng = Rng(5);
    let bf16 = QuantRegistry::get("bf16").unwrap();
    let mxfp8 = QuantRegistry::get("mxfp8").unwrap();
    let mut seen = std::collections::HashSet::new();
    for (rows, cols) in TINY_SHAPES {
        if !seen.insert((rows, cols)) {
            continue;
        }
        let v = on_grid(&mut rng, rows, cols, 112, 120);
        let bytes = bf16_bytes(&v);
        let packed = repack_bf16(&bytes, rows, cols).unwrap().unwrap();
        let tokens = 2;
        let x: Vec<f32> = (0..tokens * cols).map(|_| rng.unit()).collect();
        let run = |format, host: Vec<u8>| {
            let w = QWeight {
                name: format!("{rows}x{cols}"),
                format,
                rows,
                cols,
                host: SharedBytes::from_vec(host),
                device: None,
                ternary: false,
            };
            let input = Tensor::<2>::from_data(TensorData::new(x.clone(), [tokens, cols]), &dev);
            ReferenceQMatmul
                .matmul(&w, input, &ctx)
                .unwrap()
                .into_data()
                .try_to_vec::<f32>()
                .unwrap()
        };
        let a = run(bf16, bytes);
        let b = run(mxfp8, packed);
        assert_eq!(a.len(), tokens * rows);
        for (i, (p, q)) in a.iter().zip(&b).enumerate() {
            assert_eq!(p.to_bits(), q.to_bits(), "{rows}x{cols} [{i}]: {p} vs {q}");
        }
    }
}
