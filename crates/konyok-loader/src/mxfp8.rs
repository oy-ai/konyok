// SPDX-License-Identifier: Apache-2.0

//! Load-time repack of FP8-QAT BF16 weights into MXFP8 ([`konyok_quant::mxfp8`]), lossless or not at
//! all.
//!
//! **How the checkpoints store them.** Mistral 5 Nano (NemoChonk-Nano-95B-A7B) is trained with
//! FP8 quantisation-aware training on part of its trunk:
//!
//! * official safetensors: the attention q/k/v/o, the indexer `wq_b`, the shared experts' `w1` /
//!   `w2`, the dense FFN `w1` / `w2` and `mtp_linear` are BF16 *master* weights next to an F32
//!   `qscale_weight [out, in/32]` of powers of two. The BF16 values are NOT on the FP8 grid (about
//!   6 % of them are); Mistral's loader rounds them to `e4m3(w / qscale) · qscale` at load.
//! * `ox-ox/NemoChonk-Nano-95B-A7B-Preview-GGUF` (`BF16-MXFP4` and `BF16-MXFP4-MTP`, the
//!   `llama.cpp` PR 35025 conversion): the same tensors as GGUF BF16 (type 30), already rounded
//!   to that grid ("the weights are rounded to the grid, like Mistral's own loader does"), the
//!   scales dropped. GGUF names: `blk.N.attn_q` `[4096, 3072]`, `attn_k` / `attn_v` `[256, 3072]`,
//!   `attn_output` `[3072, 4096]` and `indexer.attn_q_b` `[512, 3072]` of the 8 attention blocks
//!   and the MTP block, `ffn_up_shexp` `[4096, 3072]` / `ffn_down_shexp` `[3072, 4096]` of the MoE
//!   blocks, `ffn_up` `[12288, 3072]` / `ffn_down` `[3072, 12288]` of the 4 dense FFN layers,
//!   `blk.40.nextn.eh_proj` `[3072, 6144]` (shapes `[rows, cols]` of `y = x · Wᵀ`). The routed
//!   experts are MXFP4 (type 39). Everything else (the GDP projections, router, latent
//!   projections, embedding, head, norms) is plain BF16 / F32 and not on any FP8 grid.
//!
//! So each of those GGUF BF16 tensors is exactly an MXFP8 tensor: [`repack`] turns it into one
//! (about half the bytes per weight of BF16) after checking every
//! value bit for bit, and keeps any tensor that is not exact as it is. The check is the selection:
//! a caller offers every BF16 matrix and gets MXFP8 back exactly for the QAT ones (a plain BF16
//! tensor is refused at its first block, so offering it costs next to nothing). From the official
//! safetensors the same MXFP8 bytes come from `konyok_quant::mxfp8::encode_block_scaled` with the
//! `qscale_weight` exponents (a rounding, by design: it is the model's FP8 forward).

use crate::source::RawTensor;
use konyok_core::{DType, Error, Result, SharedBytes};
use konyok_quant::mxfp8::{self, Refused};

/// What [`repack`] did with a tensor.
#[derive(Debug)]
pub enum Repacked {
    /// The MXFP8 tensor (same name and shape, dtype `mxfp8`, konyok-private ggml type 1008, owned
    /// bytes), equal to the BF16 one value for value.
    Mxfp8(RawTensor),
    /// Kept as it is: not a BF16 matrix whose rows are a multiple of 32 values.
    NotApplicable,
    /// Kept as it is: the first block found that is not exactly MXFP8.
    NotExact(Refused),
}

/// `t` as MXFP8 if it is a BF16 matrix (rank ≥ 2; leading dimensions fold into the rows) whose
/// every value is exactly representable, checked bit for bit after the repack
/// ([`konyok_quant::mxfp8::repack_bf16`]).
pub fn repack(t: &RawTensor) -> Result<Repacked> {
    let is_bf16 =
        t.dtype == DType::BF16 && t.ggml_type.is_none_or(|g| g == konyok_core::GgmlType::BF16);
    let Some((&cols, lead)) = t.shape.split_last() else {
        return Ok(Repacked::NotApplicable);
    };
    if !is_bf16 || lead.is_empty() || cols == 0 || !cols.is_multiple_of(mxfp8::QK) {
        return Ok(Repacked::NotApplicable);
    }
    let rows = lead
        .iter()
        .try_fold(1usize, |a, &d| a.checked_mul(d))
        .ok_or_else(|| Error::Format(format!("tensor {}: size overflows", t.name)))?;
    let packed = mxfp8::repack_bf16(t.bytes.as_slice(), rows, cols)
        .map_err(|e| Error::Format(format!("tensor {}: {e}", t.name)))?;
    Ok(match packed {
        Ok(bytes) => Repacked::Mxfp8(RawTensor {
            name: t.name.clone(),
            dtype: DType::quant("mxfp8").ok_or_else(|| Error::Internal("mxfp8 id".into()))?,
            ggml_type: Some(mxfp8::GGML_TYPE),
            shape: t.shape.clone(),
            bytes: SharedBytes::from_vec(bytes),
        }),
        Err(r) => Repacked::NotExact(r),
    })
}
