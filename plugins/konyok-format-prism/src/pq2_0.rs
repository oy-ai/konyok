// SPDX-License-Identifier: Apache-2.0

//! Prism-private PQ2_0 (llama.cpp-hh `ggml-common.h` `block_pq2_0`, `dequantize_row_pq2_0`):
//! `f16 d; u8 qs[32]`, 128 values, value j = `((qs[j/4] >> 2(j%4)) & 3) − 1`, times `d`. 34 bytes.
//! Lossless repack into two Q2_0 blocks with the same scale (test below).

use konyok_core::GgmlType;
use konyok_quant::formats::affine_two_bit;
use konyok_quant::{BlockCodec, block_format};

/// The GGUF type id Prism assigned to PQ2_0.
pub const PQ2_0_GGML_TYPE: GgmlType = GgmlType(142);

block_format! {
    /// Prism-private PQ2_0 (type 142), group 128.
    PQ2_0 {
        id: "pq2_0",
        description: "Prism PQ2_0 (type 142): 128 x 2-bit {-1,0,1,2}, f16 scale",
        ggml_type: PQ2_0_GGML_TYPE,
        elems: 128,
        bytes: 34,
        codec: BlockCodec::Affine2Bit { group: 128 },
        decode: affine_two_bit,
        vec_dot: "q8_0",
    }
}

#[cfg(test)]
mod tests {
    use half::f16;
    use konyok_core::GgmlType;
    use konyok_quant::{QuantRegistry, decode_row, format_for_ggml};

    #[test]
    fn registered_under_type_142() {
        QuantRegistry::validate().unwrap();
        assert_eq!(format_for_ggml(GgmlType(142)).unwrap().id(), "pq2_0");
    }

    #[test]
    fn pq2_0_repacks_losslessly_into_two_q2_0_blocks() {
        let mut pq = vec![0u8; 34];
        pq[..2].copy_from_slice(&f16::from_f32(-1.25).to_le_bytes());
        for (i, b) in pq[2..].iter_mut().enumerate() {
            *b = (i as u8).wrapping_mul(37);
        }
        let mut q2 = Vec::new();
        for half in pq[2..].chunks(16) {
            q2.extend_from_slice(&pq[..2]);
            q2.extend_from_slice(half);
        }
        let a = decode_row(QuantRegistry::get("pq2_0").unwrap(), &pq, 128).unwrap();
        let b = decode_row(QuantRegistry::get("q2_0").unwrap(), &q2, 128).unwrap();
        assert_eq!(a, b);
    }
}
