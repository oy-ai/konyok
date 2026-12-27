// SPDX-License-Identifier: Apache-2.0

//! MXFP8: the OCP Microscaling format (OCP MX v1.0) with FP8 E4M3 elements. A block is 32 values:
//! one E8M0 scale byte `e` then 32 E4M3 codes, 33 bytes (8.25 bits per weight); value
//! `j = e4m3(q[j]) · 2^(e − 127)`. The block layout is MXFP4's (`u8 e; u8 qs[..]`, scale first).
//!
//! * E4M3 is the OCP "FN" variant: bias 7, no infinities, `S.1111.111` is NaN, largest finite
//!   value 448, subnormals `k · 2⁻⁹` (k = 1..7). E8M0 is a biased exponent, 255 is NaN.
//! * ggml has no MXFP8 type. [`GGML_TYPE`] is an konyok-private id: it names the format inside the
//!   engine (format lookup, kernel dispatch) and is never written to a file.
//!
//! **Lossless converter.** Checkpoints trained with FP8 quantisation-aware training keep weights
//! that are FP8 values times a power-of-two block scale, stored as BF16 (Mistral 5 Nano's
//! attention, shared experts, dense FFN and `mtp_linear` in a GGUF converted with the values
//! rounded to their FP8 grid, e.g. `ox-ox/NemoChonk-Nano-95B-A7B-Preview-GGUF`). Such a tensor is
//! MXFP8 exactly. [`repack_bf16`] finds each block's scale, encodes the block only where every
//! value is exactly representable, decodes the whole result again and compares it bit for bit
//! with the BF16 input (signed zeros included). If any block of the tensor is not exact, nothing
//! is repacked: the caller keeps the BF16 tensor. The block scale is the smallest power of two
//! that brings the block's largest magnitude to ≤ 448 (on Nano's checkpoint it equals the
//! checkpoint's own `qscale_weight` for every block); no other scale can be exact where it is not
//! (a larger scale only moves values into the subnormal range, where they lose bits).
//!
//! Kernels: the tuned `#[cube]` GEMV `cube::kq_gemv_cube::qgemv_mxfp8` (decode only).

use crate::{BlockCodec, KQuantKind, QuantFormat, QuantRegistry};
use konyok_core::{Error, GgmlType, Plugin, Result, register};
use rayon::prelude::*;

/// Values per block.
pub const QK: usize = 32;
/// Bytes per block: the E8M0 scale and 32 E4M3 codes.
pub const BLOCK_BYTES: usize = 33;
/// The konyok-private type id of MXFP8 (no ggml type exists; never written to a file).
pub const GGML_TYPE: GgmlType = GgmlType(1008);
/// The largest finite E4M3 value.
pub const ELEMENT_MAX: f32 = 448.0;
/// The largest block scale exponent the converter emits: the GPU kernels build the scale as an
/// f32 `2^(e − 119)` (the `2⁸` of their E4M3-through-half decode folded in), normal for
/// `e ≤ 246`. A block that would need more (|values| ≥ 2¹²⁸) is not representable here.
pub const MAX_SCALE: u8 = 246;

/// The value of an E4M3 (OCP FN) code: NaN for `0x7F` / `0xFF`.
pub fn e4m3_to_f32(q: u8) -> f32 {
    let neg = q & 0x80 != 0;
    let e = i32::from((q >> 3) & 0xF);
    let m = f32::from(q & 7);
    if e == 15 && q & 7 == 7 {
        return f32::NAN;
    }
    let a = if e == 0 {
        m * (1.0 / 512.0)
    } else {
        (1.0 + m / 8.0) * pow2(e - 7)
    };
    if neg { -a } else { a }
}

/// The value of an E8M0 scale byte: `2^(e − 127)`, NaN for 255.
pub fn e8m0_to_f32(e: u8) -> f32 {
    match e {
        255 => f32::NAN,
        0 => f32::from_bits(0x0040_0000),
        e => f32::from_bits(u32::from(e) << 23),
    }
}

/// `2^k` for `|k| ≤ 127`, exact.
fn pow2(k: i32) -> f32 {
    f32::from_bits(((k + 127) as u32) << 23)
}

/// Decode one 33-byte block into 32 values (the reference decoder: each value is an exact f32
/// product `e4m3 · 2^(e − 127)`, no rounding happens; it overflows to ±inf only for scales the
/// converter never emits).
pub fn decode_block(b: &[u8], out: &mut [f32]) {
    let s = e8m0_to_f32(b[0]);
    for (o, &q) in out.iter_mut().zip(&b[1..BLOCK_BYTES]) {
        *o = e4m3_to_f32(q) * s;
    }
}

/// `floor(log2 |v|)` of a finite nonzero f32 (subnormals included).
fn ilog2(v: f32) -> i32 {
    let a = f64::from(v.abs());
    ((a.to_bits() >> 52) & 0x7FF) as i32 - 1023
}

/// The smallest block scale exponent `x` (the value is `2^x`) with `abs_max · 2⁻ˣ ≤ 448`; 0 for an
/// all-zero block.
fn scale_exp(abs_max: f32) -> i32 {
    if abs_max == 0.0 {
        return 0;
    }
    let x = ilog2(abs_max) - 8;
    if f64::from(abs_max) * 2f64.powi(-x) > f64::from(ELEMENT_MAX) {
        x + 1
    } else {
        x
    }
}

/// The E4M3 code of `v · 2⁻ˣ` when it is exactly an E4M3 value (finite, |·| ≤ 448, at most 4
/// significant bits, not below the subnormal step 2⁻⁹), else `None`. Signed zeros keep their sign.
pub fn e4m3_exact(v: f32, x: i32) -> Option<u8> {
    if !v.is_finite() {
        return None;
    }
    let bits = v.to_bits();
    let sign = ((bits >> 24) & 0x80) as u8;
    if v == 0.0 {
        return Some(sign);
    }
    let exponent_field = ((bits >> 23) & 0xFF) as i32;
    if exponent_field == 0 {
        return e4m3_exact_slow(f64::from(v) * 2f64.powi(-x)).map(|q| q | sign);
    }
    let mant = bits & 0x7F_FFFF;
    let es = exponent_field - 127 - x;
    if es > 8 {
        return None;
    }
    if es >= -6 {
        if mant & 0xF_FFFF != 0 {
            return None;
        }
        let mantissa = (mant >> 20) as u8;
        let field = (es + 7) as u8;
        if field == 15 && mantissa == 7 {
            return None;
        }
        return Some(sign | (field << 3) | mantissa);
    }
    if es < -9 {
        return None;
    }
    let full = (1u32 << 23) | mant;
    let sh = (14 - es) as u32;
    if full & ((1u32 << sh) - 1) != 0 {
        return None;
    }
    Some(sign | (full >> sh) as u8)
}

/// [`e4m3_exact`] of a magnitude by search over the codes (monotonic in the code for 0x00..0x7E).
fn e4m3_exact_slow(s: f64) -> Option<u8> {
    let a = s.abs();
    let (mut lo, mut hi) = (0u8, 0x7Eu8);
    while lo <= hi {
        let mid = lo + (hi - lo) / 2;
        let v = f64::from(e4m3_to_f32(mid));
        if v == a {
            return Some(mid);
        }
        if v < a {
            lo = mid + 1;
        } else if mid == 0 {
            return None;
        } else {
            hi = mid - 1;
        }
    }
    None
}

/// The nearest E4M3 code to `s` (round to nearest, ties to the even code; saturates at ±448).
fn e4m3_rne(s: f64) -> u8 {
    let sign = if s.is_sign_negative() { 0x80 } else { 0 };
    let a = s.abs();
    if a.is_nan() {
        return 0x7F;
    }
    let (mut lo, mut hi) = (0u8, 0x7Eu8);
    while lo < hi {
        let mid = lo + (hi - lo).div_ceil(2);
        if f64::from(e4m3_to_f32(mid)) <= a {
            lo = mid;
        } else {
            hi = mid - 1;
        }
    }
    if lo == 0x7E {
        return sign | lo;
    }
    let (below, above) = (f64::from(e4m3_to_f32(lo)), f64::from(e4m3_to_f32(lo + 1)));
    let q = if a - below < above - a || (a - below == above - a && lo % 2 == 0) {
        lo
    } else {
        lo + 1
    };
    sign | q
}

/// Encode one block exactly: `Some` only when every value is `e4m3 · 2^x` for the block scale
/// (see the module docs) and the scale byte is ≤ [`MAX_SCALE`].
pub fn encode_block_exact(v: &[f32]) -> Option<[u8; BLOCK_BYTES]> {
    if v.len() != QK || v.iter().any(|x| !x.is_finite()) {
        return None;
    }
    let abs_max = v.iter().fold(0f32, |m, x| m.max(x.abs()));
    let x = scale_exp(abs_max).max(-127);
    let e = x + 127;
    if e > i32::from(MAX_SCALE) {
        return None;
    }
    let mut out = [0u8; BLOCK_BYTES];
    out[0] = e as u8;
    for (o, &val) in out[1..].iter_mut().zip(v) {
        *o = e4m3_exact(val, x)?;
    }
    Some(out)
}

/// Encode one block with the given scale byte `e` (≤ [`MAX_SCALE`]), rounding every value to the
/// nearest E4M3 (ties to even, saturating at ±448): the FP8 rounding grid of a checkpoint's
/// `qscale_weight` (its power-of-two scales as E8M0). Lossy unless the values are on the grid.
pub fn encode_block_scaled(v: &[f32], e: u8) -> [u8; BLOCK_BYTES] {
    let mut out = [0u8; BLOCK_BYTES];
    out[0] = e;
    let inverse_scale = 2f64.powi(127 - i32::from(e));
    for (o, &val) in out[1..].iter_mut().zip(v) {
        *o = e4m3_rne(f64::from(val) * inverse_scale);
    }
    out
}

/// Encode one block: exactly where [`encode_block_exact`] can, else with the smallest scale that
/// fits the block's largest magnitude and every value rounded to nearest (no saturation needed).
pub fn encode_block_rne(v: &[f32]) -> [u8; BLOCK_BYTES] {
    if let Some(b) = encode_block_exact(v) {
        return b;
    }
    let abs_max = v
        .iter()
        .filter(|x| x.is_finite())
        .fold(0f32, |m, x| m.max(x.abs()));
    let e = (scale_exp(abs_max) + 127).clamp(0, i32::from(MAX_SCALE)) as u8;
    encode_block_scaled(v, e)
}

/// Why [`repack_bf16`] kept a tensor in BF16.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Refused {
    /// The first block found that is not exact (row, block index in the row).
    pub row: usize,
    pub block: usize,
}

/// `[rows, cols]` BF16 bytes (little-endian, row-major) as MXFP8 bytes (`rows · cols/32 · 33`),
/// or [`Refused`] when any block is not exactly representable (see the module docs). Every
/// packed block is decoded again and compared bit for bit with the BF16 input before `Ok(Ok)`.
/// `Err` only for malformed input (sizes).
pub fn repack_bf16(
    bytes: &[u8],
    rows: usize,
    cols: usize,
) -> Result<std::result::Result<Vec<u8>, Refused>> {
    if cols == 0 || !cols.is_multiple_of(QK) {
        return Err(Error::InvalidInput(format!(
            "mxfp8: {cols} columns is not a multiple of {QK}"
        )));
    }
    let need = rows
        .checked_mul(cols)
        .and_then(|n| n.checked_mul(2))
        .ok_or_else(|| Error::InvalidInput("mxfp8: tensor size overflows".into()))?;
    if bytes.len() != need {
        return Err(Error::InvalidInput(format!(
            "mxfp8: {rows} x {cols} BF16 is {need} bytes, have {}",
            bytes.len()
        )));
    }
    let nb = cols / QK;
    let rb = nb * BLOCK_BYTES;
    let mut out = vec![0u8; rows * rb];
    let bf = |b: &[u8], i: usize| {
        f32::from_bits(u32::from(u16::from_le_bytes([b[2 * i], b[2 * i + 1]])) << 16)
    };
    let bad = out
        .par_chunks_mut(rb.max(1))
        .zip(bytes.par_chunks(2 * cols))
        .enumerate()
        .find_map_any(|(r, (o, src))| {
            let (mut v, mut back) = ([0f32; QK], [0f32; QK]);
            for (b, ob) in o.as_chunks_mut::<BLOCK_BYTES>().0.iter_mut().enumerate() {
                for (j, x) in v.iter_mut().enumerate() {
                    *x = bf(src, b * QK + j);
                }
                let Some(encoded) = encode_block_exact(&v) else {
                    return Some(Refused { row: r, block: b });
                };
                *ob = encoded;
                decode_block(ob, &mut back);
                if back.iter().zip(&v).any(|(p, q)| p.to_bits() != q.to_bits()) {
                    return Some(Refused { row: r, block: b });
                }
            }
            None
        });
    Ok(match bad {
        Some(r) => Err(r),
        None => Ok(out),
    })
}

/// MXFP8 as a [`QuantFormat`] plugin (`mxfp8`, konyok-private type [`GGML_TYPE`]).
#[derive(Debug)]
pub struct Mxfp8;

impl Plugin for Mxfp8 {
    fn id(&self) -> &'static str {
        "mxfp8"
    }
    fn description(&self) -> &'static str {
        "OCP MXFP8: 32 x FP8 E4M3, E8M0 block scale (33 bytes; konyok-private type 1008)"
    }
}

impl QuantFormat for Mxfp8 {
    fn ggml_type(&self) -> Option<GgmlType> {
        Some(GGML_TYPE)
    }
    fn block_elems(&self) -> usize {
        QK
    }
    fn block_bytes(&self) -> usize {
        BLOCK_BYTES
    }
    fn decode_block(&self, block: &[u8], out: &mut [f32]) -> Result<()> {
        if block.len() != BLOCK_BYTES || out.len() != QK {
            return Err(Error::InvalidInput(format!(
                "mxfp8: block of {} bytes / {} outputs, expected {BLOCK_BYTES} / {QK}",
                block.len(),
                out.len()
            )));
        }
        decode_block(block, out);
        Ok(())
    }
    fn encode_block(&self, input: &[f32], out: &mut [u8]) -> Result<()> {
        if input.len() != QK || out.len() != BLOCK_BYTES {
            return Err(Error::InvalidInput(format!(
                "mxfp8: encode {} values into {} bytes",
                input.len(),
                out.len()
            )));
        }
        out.copy_from_slice(&encode_block_rne(input));
        Ok(())
    }
    fn codec(&self) -> BlockCodec {
        BlockCodec::KQuant(KQuantKind::Mxfp8)
    }
}

register!(QuantRegistry, Mxfp8);

#[cfg(test)]
#[path = "mxfp8_tests.rs"]
mod tests;
