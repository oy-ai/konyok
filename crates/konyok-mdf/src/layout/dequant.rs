// SPDX-License-Identifier: Apache-2.0

//! 5L04 (H). Layout adapter `dequant`.

use crate::layout::{Data, Laid, Tensors, dequant_ty};
use crate::resolved::TensorTy;
use crate::schema::{Adapter, DequantTo};
use konyok_core::{Error, GgmlType, Result};
use konyok_quant::QuantFormat;
use konyok_quant::formats::Q8_0;

/// ggml IQ4_NL (20): 32 values in 18 bytes, an f16 scale and 16 nibbles.
const IQ4_NL: GgmlType = GgmlType(20);

/// 5L04. `dequant` (D8): same type = no copy; IQ4_NL → `q8_0` is the exact transcode that keeps the block scale; otherwise decode each innermost row (`konyok_quant::decode_row`), then f32 / f16 bytes or `Q8_0::encode_block`.
pub(crate) fn apply(
    a: &Adapter,
    x: Laid,
    file: &[u8],
    _src: &str,
    _t: &dyn Tensors,
) -> Result<Laid> {
    let Adapter::Dequant(to) = a else {
        return Err(Error::Format("dequant: not a dequant adapter".into()));
    };
    let to = *to;
    let ggml = dequant_ty(to);
    if ggml == x.ty.ggml {
        return Ok(x);
    }
    let src: &[u8] = match &x.data {
        Data::View { off, len } => usize::try_from(*off)
            .ok()
            .zip(usize::try_from(*len).ok())
            .and_then(|(o, l)| file.get(o..o.checked_add(l)?))
            .ok_or_else(|| Error::Format("dequant: view outside the file tensor".into()))?,
        Data::Owned(v) => v,
    };
    if x.ty.ggml == IQ4_NL && to == DequantTo::Q8_0 {
        let nb = src.len() / 18;
        let mut out = vec![0u8; nb * 34];
        for b in 0..nb {
            let x = &src[18 * b..18 * b + 18];
            let o = &mut out[34 * b..34 * b + 34];
            o[0] = x[0];
            o[1] = x[1];
            for j in 0..16 {
                o[2 + j] =
                    konyok_quant::ggml_tables::KVALUES_IQ4NL[(x[2 + j] & 0xf) as usize] as u8;
                o[2 + j + 16] =
                    konyok_quant::ggml_tables::KVALUES_IQ4NL[(x[2 + j] >> 4) as usize] as u8;
            }
        }
        return Ok(Laid {
            ty: TensorTy {
                shape: x.ty.shape,
                ggml,
            },
            data: Data::Owned(out),
        });
    }
    let fmt = konyok_quant::format_for_ggml(x.ty.ggml)?;
    let k = x.ty.shape.last().map_or(1, |&d| d as usize);
    let rb = konyok_quant::row_bytes(fmt, k)?;
    let mut vals: Vec<f32> = Vec::new();
    for row in src.chunks_exact(rb.max(1)) {
        vals.extend(konyok_quant::decode_row(fmt, row, k)?);
    }
    let out: Vec<u8> = match to {
        DequantTo::F32 => vals.iter().flat_map(|v| v.to_le_bytes()).collect(),
        DequantTo::F16 => vals
            .iter()
            .flat_map(|v| half::f16::from_f32(*v).to_le_bytes())
            .collect(),
        DequantTo::Q8_0 => {
            if !k.is_multiple_of(32) {
                return Err(Error::Format(format!(
                    "q8_0: width {k} is not a block of 32"
                )));
            }
            let mut out = vec![0u8; vals.len() / 32 * 34];
            for (v, o) in vals
                .as_chunks::<32>()
                .0
                .iter()
                .zip(out.as_chunks_mut::<34>().0)
            {
                Q8_0.encode_block(v, o)?;
            }
            out
        }
    };
    Ok(Laid {
        ty: TensorTy {
            shape: x.ty.shape,
            ggml,
        },
        data: Data::Owned(out),
    })
}
