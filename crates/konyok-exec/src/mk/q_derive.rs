// SPDX-License-Identifier: Apache-2.0

//! Task F-q-04 (H;  §3.6; stub from S-q-0): the q load-time weight conversions
//! (`q:metal/mod.rs` `229–261` at `4c1df10`, `@m 341–463`: `f16_to_q8`, `f32_to_q8`, `rows_f32`,
//! `rows_wt`, `f32_wt`, `iq4nl_to_q8`; `interleave` of `with_opts`), as byte converters for
//! `mk/q.rs` [`super::q::derive`]: `rows` = whole rows of ggml type `ty`, `k` values each, `n` of
//! them; the result is the device weight's bytes. No `Ctx`: `PlanLoad::derived` stores them.
//!
//! Replace the `not_yet` bodies (`f16_to_q8` / `f32_to_q8` / `iq4nl_to_q8` / `rows_f32` math moved
//! unchanged; dequantisation through `konyok_quant` as the plugin's `quant::dequant_row`). Accept:
//! `cargo test -p konyok-exec --test mk_q_derive` (each converter against the plugin's on the tiny rows
//! of the test).

#![allow(dead_code)]

use konyok_core::{Error, GgmlType, Result};

/// ggml IQ4_NL (the plugin's `quant::IQ4_NL`; `konyok_core` has no constant for it).
const IQ4_NL: u32 = 20;

/// `f32_to_q8(rows_f32(..))` (`f16_to_q8` for F16, `iq4nl_to_q8` for IQ4_NL: exact): Q8_0 bytes.
pub(crate) fn to_q8(ty: u32, rows: &[u8], k: usize, n: usize) -> Result<Vec<u8>> {
    if ty == IQ4_NL {
        return Ok(iq4nl_to_q8(rows, k, n));
    }
    let v = rows_f32(ty, rows, k, n)?;
    let rb = k / 32 * 34;
    let mut out = vec![0u8; n * rb];
    for r in 0..n {
        for b in 0..k / 32 {
            let x = &v[r * k + b * 32..r * k + b * 32 + 32];
            let amax = x.iter().fold(0f32, |m, a| m.max(a.abs()));
            let d = amax / 127.0;
            let id = if d > 0.0 { 1.0 / d } else { 0.0 };
            let o = r * rb + b * 34;
            out[o..o + 2].copy_from_slice(&half::f16::from_f32(d).to_bits().to_le_bytes());
            for i in 0..32 {
                out[o + 2 + i] = ((x[i] * id).round() as i32).clamp(-128, 127) as i8 as u8;
            }
        }
    }
    Ok(out)
}

/// `rows_f32` as bytes (`f32_wt`): little-endian f32.
pub(crate) fn to_f32(ty: u32, rows: &[u8], k: usize, n: usize) -> Result<Vec<u8>> {
    Ok(rows_f32(ty, rows, k, n)?
        .iter()
        .flat_map(|x| x.to_le_bytes())
        .collect())
}

/// `with_opts`' `interleave(up, 4)`: Q8_0 rows `s n + i` → row `i 4 + s` (4 stream groups).
pub(crate) fn interleave4(ty: u32, rows: &[u8], k: usize, n: usize) -> Result<Vec<u8>> {
    let own;
    let src = if ty == super::q::Q8_0 {
        rows
    } else {
        own = to_q8(ty, rows, k, n)?;
        &own
    };
    if !n.is_multiple_of(4) {
        return Err(Error::Format(format!(
            "interleave4: {n} rows is not a multiple of 4"
        )));
    }
    let rb = k / 32 * 34;
    let g = n / 4;
    let mut out = vec![0u8; n * rb];
    for s in 0..4 {
        for i in 0..g {
            out[(i * 4 + s) * rb..(i * 4 + s + 1) * rb]
                .copy_from_slice(&src[(s * g + i) * rb..(s * g + i + 1) * rb]);
        }
    }
    Ok(out)
}

/// Rows `0..n` of ggml type `ty` decoded to f32 (`rows_f32`): dequantisation through `konyok_quant`,
/// as the plugin's `quant::dequant_row`.
fn rows_f32(ty: u32, rows: &[u8], k: usize, n: usize) -> Result<Vec<f32>> {
    let f = konyok_quant::format_for_ggml(GgmlType(ty))?;
    let rb = konyok_quant::row_bytes(f, k)?;
    let (be, bb) = (f.block_elems(), f.block_bytes());
    let mut v = vec![0f32; n * k];
    for (i, o) in v.chunks_mut(k).enumerate() {
        for (b, x) in rows[i * rb..(i + 1) * rb]
            .chunks_exact(bb)
            .zip(o.chunks_exact_mut(be))
        {
            f.decode_block(b, x)?;
        }
    }
    Ok(v)
}

/// Q8_0 copy of an IQ4_NL table (`iq4nl_to_q8`): the same 32-value blocks with one f16 scale, the
/// codebook values are int8, so the copy is exact (the embedding kernel reads Q8_0 rows).
fn iq4nl_to_q8(src: &[u8], k: usize, rows: usize) -> Vec<u8> {
    use konyok_quant::ggml_tables::KVALUES_IQ4NL;
    let nb = rows * k / 32;
    let mut out = vec![0u8; nb * 34];
    for b in 0..nb {
        let x = &src[18 * b..18 * b + 18];
        let o = &mut out[34 * b..34 * b + 34];
        o[0] = x[0];
        o[1] = x[1];
        for j in 0..16 {
            o[2 + j] = KVALUES_IQ4NL[(x[2 + j] & 0xf) as usize] as u8;
            o[2 + j + 16] = KVALUES_IQ4NL[(x[2 + j] >> 4) as usize] as u8;
        }
    }
    out
}

/// F-q-04 accept: `cargo test -p konyok-exec --lib mk::q_derive`.
#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    /// Frozen host oracle: ggml type ids and `dequant_row` of the retired qwen4exp plugin
    /// (`quant.rs`; bit-exact with ggml's `dequantize_row_*`), for the four types these tests read.
    mod pq {
        use half::f16;
        use konyok_quant::ggml_tables::KVALUES_IQ4NL;

        pub const F32: u32 = 0;
        pub const F16: u32 = 1;
        pub const Q8_0: u32 = 8;
        pub const IQ4_NL: u32 = 20;

        pub fn dequant_row(ty: u32, b: &[u8], y: &mut [f32]) {
            match ty {
                F32 => {
                    for (i, v) in y.iter_mut().enumerate() {
                        *v = f32::from_le_bytes([
                            b[4 * i],
                            b[4 * i + 1],
                            b[4 * i + 2],
                            b[4 * i + 3],
                        ]);
                    }
                }
                F16 => {
                    for (i, v) in y.iter_mut().enumerate() {
                        *v = f16::from_le_bytes([b[2 * i], b[2 * i + 1]]).to_f32();
                    }
                }
                IQ4_NL => {
                    for (i, o) in y.chunks_mut(32).enumerate() {
                        let x = &b[18 * i..18 * i + 18];
                        let d = f16::from_le_bytes([x[0], x[1]]).to_f32();
                        for j in 0..16 {
                            o[j] = d * f32::from(KVALUES_IQ4NL[(x[2 + j] & 0xf) as usize]);
                            o[j + 16] = d * f32::from(KVALUES_IQ4NL[(x[2 + j] >> 4) as usize]);
                        }
                    }
                }
                Q8_0 => {
                    for (i, o) in y.chunks_mut(32).enumerate() {
                        let x = &b[34 * i..34 * i + 34];
                        let d = f16::from_le_bytes([x[0], x[1]]).to_f32();
                        for j in 0..32 {
                            o[j] = f32::from(x[2 + j] as i8) * d;
                        }
                    }
                }
                _ => y.fill(f32::NAN),
            }
        }
    }

    /// ggml `quantize_row_q8_0` (the plugin's `f32_to_q8`).
    fn q8_ref(v: &[f32]) -> Vec<u8> {
        let mut out = Vec::new();
        for b in v.chunks(32) {
            let amax = b.iter().fold(0f32, |a, x| a.max(x.abs()));
            let d = amax / 127.0;
            let id = if d > 0.0 { 1.0 / d } else { 0.0 };
            out.extend_from_slice(&half::f16::from_f32(d).to_bits().to_le_bytes());
            for x in b {
                out.push(((x * id).round() as i32).clamp(-128, 127) as i8 as u8);
            }
        }
        out
    }

    fn vals(n: usize) -> Vec<f32> {
        (0..n)
            .map(|i| ((i * 37 % 101) as f32 - 50.0) / 7.0)
            .collect()
    }

    fn le(v: &[f32]) -> Vec<u8> {
        v.iter().flat_map(|x| x.to_le_bytes()).collect()
    }

    #[test]
    fn q8_of_f32_and_f16() {
        let v = vals(2 * 64);
        assert_eq!(to_q8(pq::F32, &le(&v), 64, 2).unwrap(), q8_ref(&v));
        let h: Vec<u8> = v
            .iter()
            .flat_map(|x| half::f16::from_f32(*x).to_bits().to_le_bytes())
            .collect();
        let hv: Vec<f32> = v.iter().map(|x| half::f16::from_f32(*x).to_f32()).collect();
        assert_eq!(to_q8(pq::F16, &h, 64, 2).unwrap(), q8_ref(&hv));
    }

    /// IQ4_NL → Q8_0 is exact: both rows decode to the same values.
    #[test]
    fn q8_of_iq4nl_is_exact() {
        let mut src = Vec::new();
        for b in 0..4u8 {
            src.extend_from_slice(
                &half::f16::from_f32(0.5 + f32::from(b))
                    .to_bits()
                    .to_le_bytes(),
            );
            src.extend((0..16u8).map(|i| i.wrapping_mul(7).wrapping_add(b)));
        }
        let q = to_q8(pq::IQ4_NL, &src, 64, 2).unwrap();
        assert_eq!(q.len(), 2 * 2 * 34);
        let (mut a, mut b) = (vec![0f32; 64], vec![0f32; 64]);
        for r in 0..2 {
            pq::dequant_row(pq::IQ4_NL, &src[r * 36..(r + 1) * 36], &mut a);
            pq::dequant_row(pq::Q8_0, &q[r * 68..(r + 1) * 68], &mut b);
            assert_eq!(a, b, "row {r}");
        }
    }

    #[test]
    fn f32_of_rows() {
        let v = vals(3 * 32);
        let h: Vec<u8> = v
            .iter()
            .flat_map(|x| half::f16::from_f32(*x).to_bits().to_le_bytes())
            .collect();
        let got = to_f32(pq::F16, &h, 32, 3).unwrap();
        let mut want = vec![0f32; 96];
        pq::dequant_row(pq::F16, &h, &mut want);
        assert_eq!(got, le(&want));
        assert_eq!(to_f32(pq::F32, &le(&v), 32, 3).unwrap(), le(&v));
    }

    /// 4 stream groups of 2 rows: row `i 4 + s` of the copy = row `s 2 + i`.
    #[test]
    fn interleave_by_stream() {
        let rows: Vec<u8> = (0..8u8).flat_map(|r| [r; 34]).collect();
        let got = interleave4(pq::Q8_0, &rows, 32, 8).unwrap();
        let order: Vec<u8> = got.chunks(34).map(|c| c[0]).collect();
        assert_eq!(order, [0, 2, 4, 6, 1, 3, 5, 7]);
    }
}
