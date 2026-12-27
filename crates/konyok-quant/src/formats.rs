// SPDX-License-Identifier: Apache-2.0

//! Built-in format plugins. Decoders here are the bit-exact references; keep them branch-light and
//! obviously equal to the C they mirror (cite the function).

use crate::BlockCodec;
use half::{bf16, f16};
use konyok_core::{DType, Error, GgmlType, Result};

/// `Error::InvalidInput` unless `block` holds `bytes` bytes and `out` `elems` values.
pub fn check_block(id: &str, block: &[u8], bytes: usize, out: &[f32], elems: usize) -> Result<()> {
    if block.len() != bytes || out.len() != elems {
        return Err(Error::InvalidInput(format!(
            "{id}: block of {} bytes / {} outputs, expected {bytes} / {elems}",
            block.len(),
            out.len()
        )));
    }
    Ok(())
}

/// Declare and register one [`QuantFormat`] plugin: the block geometry, the codec and the decoder
/// `fn(&[u8], &mut [f32])`, which runs after [`check_block`]. Optional: `vec_dot`, the ggml CPU
/// `vec_dot_type`, and `methods`, further trait methods.
#[macro_export]
macro_rules! block_format {
    ($(#[$meta:meta])* $name:ident {
        id: $id:expr,
        description: $description:expr,
        ggml_type: $ggml:expr,
        elems: $elems:expr,
        bytes: $bytes:expr,
        codec: $codec:expr,
        decode: $decode:expr
        $(, vec_dot: $dot:expr)?
        $(, methods: { $($method:tt)* })?
        $(,)?
    }) => {
        $(#[$meta])*
        #[derive(Debug)]
        pub struct $name;
        impl ::konyok_core::Plugin for $name {
            fn id(&self) -> &'static str {
                $id
            }
            fn description(&self) -> &'static str {
                $description
            }
        }
        impl $crate::QuantFormat for $name {
            fn ggml_type(&self) -> Option<::konyok_core::GgmlType> {
                Some($ggml)
            }
            fn block_elems(&self) -> usize {
                $elems
            }
            fn block_bytes(&self) -> usize {
                $bytes
            }
            fn decode_block(&self, block: &[u8], out: &mut [f32]) -> ::konyok_core::Result<()> {
                $crate::formats::check_block($id, block, $bytes, out, $elems)?;
                let decode: fn(&[u8], &mut [f32]) = $decode;
                decode(block, out);
                Ok(())
            }
            fn codec(&self) -> $crate::BlockCodec {
                $codec
            }
            $(fn ggml_cpu_vec_dot_type(&self) -> Option<&'static str> {
                Some($dot)
            })?
            $($($method)*)?
        }
        ::konyok_core::register!($crate::QuantRegistry, $name);
    };
}

fn f16_at(b: &[u8], i: usize) -> f32 {
    f16::from_le_bytes([b[i], b[i + 1]]).to_f32()
}

block_format! {
    /// IEEE f32.
    F32 {
        id: "f32",
        description: "IEEE f32",
        ggml_type: GgmlType::F32,
        elems: 1,
        bytes: 4,
        codec: BlockCodec::Plain(DType::F32),
        decode: |block, out| out[0] = f32::from_le_bytes([block[0], block[1], block[2], block[3]]),
    }
}

block_format! {
    /// IEEE f16.
    F16 {
        id: "f16",
        description: "IEEE f16",
        ggml_type: GgmlType::F16,
        elems: 1,
        bytes: 2,
        codec: BlockCodec::Plain(DType::F16),
        decode: |block, out| out[0] = f16_at(block, 0),
        vec_dot: "f16",
    }
}

block_format! {
    /// bfloat16.
    BF16 {
        id: "bf16",
        description: "bfloat16",
        ggml_type: GgmlType::BF16,
        elems: 1,
        bytes: 2,
        codec: BlockCodec::Plain(DType::BF16),
        decode: |block, out| out[0] = bf16::from_le_bytes([block[0], block[1]]).to_f32(),
        vec_dot: "bf16",
    }
}

block_format! {
    /// ggml Q8_0: `ggml_half d; int8_t qs[32]` (`dequantize_row_q8_0`).
    Q8_0 {
        id: "q8_0",
        description: "ggml Q8_0: 32 x i8, f16 scale",
        ggml_type: GgmlType::Q8_0,
        elems: 32,
        bytes: 34,
        codec: BlockCodec::SymInt8 { group: 32 },
        decode: |block, out| {
            let scale = f16_at(block, 0);
            for (value, &code) in out.iter_mut().zip(&block[2..]) {
                *value = f32::from(code as i8) * scale;
            }
        },
        methods: {
            /// `quantize_row_q8_0_ref`: d = peak/127, q = round(x/d) (round-half-away-from-zero, as C `roundf`).
            fn encode_block(&self, input: &[f32], out: &mut [u8]) -> Result<()> {
                if input.len() != 32 || out.len() != 34 {
                    return Err(Error::InvalidInput("q8_0 encode: bad sizes".into()));
                }
                let peak = input.iter().fold(0.0f32, |m, v| m.max(v.abs()));
                let d = peak / 127.0;
                let id = if d != 0.0 { 1.0 / d } else { 0.0 };
                out[..2].copy_from_slice(&f16::from_f32(d).to_le_bytes());
                for (o, &x) in out[2..].iter_mut().zip(input) {
                    *o = ((x * id).round() as i8) as u8;
                }
                Ok(())
            }
        },
    }
}

/// The 2-bit affine codec shared by Q2_0 and plugin formats with other group sizes (Prism PQ2_0 in
/// `plugins/konyok-format-prism`): `dequantize_row_q2_0`; value j = `((qs[j/4] >> (2*(j%4))) & 3) - 1`,
/// times the block's f16 scale. `qk` = values per block (`2 + qk/4` bytes).
pub fn decode_2bit(id: &str, block: &[u8], out: &mut [f32], qk: usize) -> Result<()> {
    check_block(id, block, 2 + qk / 4, out, qk)?;
    affine_two_bit(block, out);
    Ok(())
}

/// The values of [`decode_2bit`] for a block whose sizes are checked.
pub fn affine_two_bit(block: &[u8], out: &mut [f32]) {
    let d = f16_at(block, 0);
    let qs = &block[2..];
    for (j, o) in out.iter_mut().enumerate() {
        let q = (qs[j / 4] >> ((j % 4) * 2)) & 0x03;
        *o = (i32::from(q) - 1) as f32 * d;
    }
}

block_format! {
    /// Upstream ggml Q2_0 (type 42), group 64.
    Q2_0 {
        id: "q2_0",
        description: "ggml Q2_0 (upstream, type 42): 64 x 2-bit {-1,0,1,2}, f16 scale",
        ggml_type: GgmlType::Q2_0,
        elems: 64,
        bytes: 18,
        codec: BlockCodec::Affine2Bit { group: 64 },
        decode: affine_two_bit,
        vec_dot: "q8_0",
    }
}

#[cfg(test)]
mod tests {
    use crate::{QuantRegistry, decode_row, format_for_ggml};
    use half::f16;
    use konyok_core::GgmlType;

    #[test]
    fn registry_has_m1_formats() {
        QuantRegistry::validate().unwrap();
        for id in ["f32", "f16", "bf16", "q8_0", "q2_0"] {
            assert!(QuantRegistry::get(id).is_some(), "{id}");
        }
        assert_eq!(format_for_ggml(GgmlType(42)).unwrap().id(), "q2_0");
        assert!(format_for_ggml(GgmlType(9999)).is_err());
    }

    /// Scale 0.5; the codes 00, 01, 10, 11 of byte 0 are the values -1, 0, 1, 2.
    #[test]
    fn q2_0_codec_matches_ggml() {
        let mut blk = vec![0u8; 18];
        blk[..2].copy_from_slice(&f16::from_f32(0.5).to_le_bytes());
        blk[2] = 0b11_10_01_00;
        let out = decode_row(QuantRegistry::get("q2_0").unwrap(), &blk, 64).unwrap();
        assert_eq!(&out[..4], &[-0.5, 0.0, 0.5, 1.0]);
        assert_eq!(out[4], -0.5, "code 00 in the zeroed rest");
    }

    #[test]
    fn q8_0_roundtrip_is_close() {
        let fmt = QuantRegistry::get("q8_0").unwrap();
        let x: Vec<f32> = (0..32).map(|i| (i as f32 - 16.0) / 7.0).collect();
        let mut blk = vec![0u8; 34];
        fmt.encode_block(&x, &mut blk).unwrap();
        let y = decode_row(fmt, &blk, 32).unwrap();
        let amax = x.iter().fold(0.0f32, |m, v| m.max(v.abs()));
        for (a, b) in x.iter().zip(&y) {
            assert!((a - b).abs() <= amax / 127.0);
        }
    }
}
