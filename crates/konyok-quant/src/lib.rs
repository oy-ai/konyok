// SPDX-License-Identifier: Apache-2.0

#![allow(missing_docs)]

//! `konyok-quant` — quantisation formats and quantised matmul.
//!
//! * [`QuantFormat`] plugins describe one block format bit-exactly (block size, bytes per block,
//!   ggml type id, reference decode/encode). Adding a format = one `register!` (here or in a plugin
//!   crate); loaders map GGUF type ids through [`QuantRegistry`] — no table to edit.
//! * [`QWeight`] is a quantised 2-D weight: packed bytes on the host (zero-copy from the file) and,
//!   once uploaded, on the device.
//! * [`QMatmulKernel`] plugins compute `y = x · Wᵀ` for some formats/backends. The reference kernel
//!   (dequantise row-by-row on the host, honour the numerics profile) runs everywhere; the CubeCL
//!   kernels (fused dequant + GEMV for decode, dequant + tiled GEMM for prefill) are the fast path.
//!
//! Exact layouts (from llama.cpp-hh `ggml/src/ggml-common.h`, `ggml-quants.c`):
//! * `Q8_0`: 32 values; `f16 d` + `i8 qs[32]`; x = d·q. 34 bytes.
//! * `Q2_0` (upstream type 42): 64 values; `f16 d` + `u8 qs[16]`; value j = bits `(qs[j/4] >> 2·(j%4)) & 3`,
//!   decoded `{00:-1, 01:0, 10:+1, 11:+2}` i.e. `(q-1)·d`. 18 bytes.
//! * `PQ2_0` (Prism type 142) is NOT here: it is a checkpoint-vendor format, registered by
//!   `plugins/konyok-format-prism` with `codec() = Affine2Bit { group: 128 }`. Kernels key on
//!   [`BlockCodec`], never on format ids, so a new group size needs no kernel edit.
//! * `F16`, `BF16`, `F32`: plain little-endian.

pub mod act;
pub mod cpu;
pub mod ggml_tables;

konyok_core::plugin_anchor!();
#[path = "sk/for_each_fmt.rs"]
mod for_each_fmt;
pub mod knobs;
konyok_backend::with_cube! {
    pub mod cube;
    /// The skeleton kernels of konyok M4b (one decoder per format, `sk/dq/<fmt>.rs`).
    pub mod sk;
}

konyok_backend::with_cube! {
    /// Device launchers (konyok M4 template T-L), one file each, found by `build.rs`.
    mod dev {
        include!(concat!(env!("OUT_DIR"), "/dev.rs"));
    }
    /// Keep-or-kill cases (konyok M4 template T-KK), one file each, found by `build.rs`.
    mod kk {
        include!(concat!(env!("OUT_DIR"), "/kk.rs"));
    }
}
pub mod cuda_emu;
pub mod dense;
pub mod formats;
pub mod ggml;
pub mod input_grad;
pub mod matmul;
pub mod mxfp8;
pub mod oracle;

use konyok_core::{Error, GgmlType, Plugin, Result, declare_registry};

pub use formats::decode_2bit;
pub use matmul::{QMatmulKernel, QMatmulRegistry, QWeight};

/// How a format's blocks are laid out, for kernels that decode in registers. Kernels (CubeCL GEMV,
/// the SIMD CPU kernel) dispatch on this, not on plugin ids; `Opaque` formats only work with the
/// reference kernel (`decode_block`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BlockCodec {
    /// One little-endian element per block.
    Plain(konyok_core::DType),
    /// `f16 d; i8 qs[group]`, `x = d·q` (the Q8_0 family).
    SymInt8 { group: usize },
    /// `f16 d; u8 qs[group/4]`, 2-bit codes, `x = (q − 1)·d` (Q2_0 = group 64, Prism PQ2_0 = 128).
    Affine2Bit { group: usize },
    /// ggml k-quant super-blocks of 256 values (`plugins/konyok-format-kquant`): the reference
    /// kernel decodes them, and on Metal the hand-written MSL kernels of `cube::kq` run them.
    /// There is no ggml dot emulation (`CpuDot` / `CudaDot`) for them.
    KQuant(KQuantKind),
    /// Anything else: reference decode only.
    Opaque,
}

/// The ggml block layouts of [`BlockCodec::KQuant`] (`ggml-common.h`): the k-quants and, under
/// the same codec (reference decode + the Metal MSL kernels of `cube::kq`, no ggml dot
/// emulation), the i-quants, the legacy 32-value formats other than Q8_0 / Q2_0, MXFP4, and the
/// non-ggml OCP MXFP8 ([`crate::mxfp8`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum KQuantKind {
    /// `f16 d; f16 dmin; u8 scales[12]; u8 qs[128]` (144 bytes).
    Q4K,
    /// `f16 d; f16 dmin; u8 scales[12]; u8 qh[32]; u8 qs[128]` (176 bytes).
    Q5K,
    /// `u8 ql[128]; u8 qh[64]; i8 scales[16]; f16 d` (210 bytes).
    Q6K,
    /// `u8 scales[16]; u8 qs[64]; f16 d; f16 dmin` (84 bytes).
    Q2K,
    /// `u8 hmask[32]; u8 qs[64]; u8 scales[12]; f16 d` (110 bytes).
    Q3K,
    /// `f16 d; u16 qs[32]` (66 bytes, 256 values).
    Iq2Xxs,
    /// `f16 d; u16 qs[32]; u8 scales[8]` (74 bytes).
    Iq2Xs,
    /// `f16 d; u8 qs[64]; u8 qh[8]; u8 scales[8]` (82 bytes).
    Iq2S,
    /// `f16 d; u8 qs[96]` (98 bytes).
    Iq3Xxs,
    /// `f16 d; u8 qs[64]; u8 qh[8]; u8 signs[32]; u8 scales[4]` (110 bytes).
    Iq3S,
    /// `f16 d; u8 qs[16]` (18 bytes, 32 values).
    Iq4Nl,
    /// `f16 d; u16 scales_h; u8 scales_l[4]; u8 qs[128]` (136 bytes).
    Iq4Xs,
    /// `f16 d; u8 qs[16]` (18 bytes, 32 values).
    Q4_0,
    /// `f16 d; f16 m; u8 qs[16]` (20 bytes, 32 values).
    Q4_1,
    /// `f16 d; u8 qh[4]; u8 qs[16]` (22 bytes, 32 values).
    Q5_0,
    /// `f16 d; f16 m; u8 qh[4]; u8 qs[16]` (24 bytes, 32 values).
    Q5_1,
    /// `u8 e (E8M0); u8 qs[16]` (17 bytes, 32 values).
    Mxfp4,
    /// `u8 e (E8M0); u8 qs[32]` (33 bytes, 32 FP8 E4M3 values): OCP MXFP8, not a ggml format
    /// ([`crate::mxfp8`], konyok-private type id), under this codec for the same treatment (reference
    /// decode + the Metal kernels of `cube::kq`).
    Mxfp8,
}

impl BlockCodec {
    /// Whether ggml's CPU / CUDA dot products of this codec are emulated (`GgmlCpu` / `GgmlCuda`
    /// profiles); `false` for `KQuant` and `Opaque`, which run in `F32` / `TorchF32` only.
    pub fn has_ggml_dot(self) -> bool {
        !matches!(self, BlockCodec::KQuant(_) | BlockCodec::Opaque)
    }
}

/// A block-quantised (or plain) storage format.
pub trait QuantFormat: Plugin {
    /// The GGUF type id, if the format exists in GGUF.
    fn ggml_type(&self) -> Option<GgmlType>;

    /// Values per block (1 for plain types).
    fn block_elems(&self) -> usize;

    /// Bytes per block.
    fn block_bytes(&self) -> usize;

    /// Decode one block (`block_bytes` bytes) into `block_elems` f32 values. Bit-exact with ggml's
    /// `dequantize_row_*`.
    fn decode_block(&self, block: &[u8], out: &mut [f32]) -> Result<()>;

    /// Encode one block (used for activation-quantisation emulation and for writing test models).
    /// Bit-exact with ggml's `quantize_row_*_ref` where one exists.
    fn encode_block(&self, _input: &[f32], _out: &mut [u8]) -> Result<()> {
        Err(Error::Unsupported(format!("{}: encode", self.id())))
    }

    /// The block layout for register-decoding kernels.
    fn codec(&self) -> BlockCodec {
        BlockCodec::Opaque
    }

    /// The ggml CPU `vec_dot_type` (activation format) used with this weight format, if any.
    /// Under `NumericsProfile::GgmlCpu` the activation is rounded to this format before the dot:
    /// `q8_0` for Q2_0/PQ2_0/Q8_0, `f16` for F16 weights, `bf16` for BF16 weights (ggml-cpu.c
    /// `type_traits_cpu`), `None` = f32 dot.
    fn ggml_cpu_vec_dot_type(&self) -> Option<&'static str> {
        None
    }
}

declare_registry!(
    /// Every compiled-in quant format.
    pub QuantRegistry => dyn QuantFormat
);

/// Look a format up by GGUF type id.
pub fn format_for_ggml(t: GgmlType) -> Result<&'static dyn QuantFormat> {
    QuantRegistry::all()
        .into_iter()
        .find(|f| f.ggml_type() == Some(t))
        .ok_or_else(|| Error::Unsupported(format!("GGUF tensor type {} has no quant plugin", t.0)))
}

/// Bytes needed for `n` values in `fmt` (checked: shapes come from untrusted headers).
pub fn row_bytes(fmt: &dyn QuantFormat, n: usize) -> Result<usize> {
    let be = fmt.block_elems();
    if be == 0 || !n.is_multiple_of(be) {
        return Err(Error::Format(format!(
            "{}: {n} values is not a multiple of the block size {be}",
            fmt.id()
        )));
    }
    (n / be)
        .checked_mul(fmt.block_bytes())
        .ok_or_else(|| Error::Format("row size overflows".into()))
}

/// Decode a whole row of `n` values (reference path).
pub fn decode_row(fmt: &dyn QuantFormat, bytes: &[u8], n: usize) -> Result<Vec<f32>> {
    let need = row_bytes(fmt, n)?;
    if bytes.len() < need {
        return Err(Error::Format(format!(
            "{}: row needs {need} bytes, have {}",
            fmt.id(),
            bytes.len()
        )));
    }
    let mut out = vec![0.0f32; n];
    let (bb, be) = (fmt.block_bytes(), fmt.block_elems());
    for (blk, o) in bytes[..need].chunks_exact(bb).zip(out.chunks_exact_mut(be)) {
        fmt.decode_block(blk, o)?;
    }
    Ok(out)
}

konyok_backend::with_cube! {
    /// `a (+ b)` → RMSNorm (`w`) in one Metal MSL kernel (`cube::kq::add_rms_norm`): `Some((a + b
    /// when b, normed))`, `None` where it does not run (not Metal).
    #[allow(clippy::type_complexity)]
    pub fn fused_add_rms_norm(
        a: &burn::tensor::Tensor<2>,
        b: Option<&burn::tensor::Tensor<2>>,
        w: &burn::tensor::Tensor<1>,
        eps: f32,
    ) -> Result<Option<(Option<burn::tensor::Tensor<2>>, burn::tensor::Tensor<2>)>> {
        cube::kq::add_rms_norm(a, b, w, eps)
    }
}
konyok_backend::without_cube! {
    /// Without a CubeCL runtime: always `None`.
    #[allow(clippy::type_complexity)]
    pub fn fused_add_rms_norm(
        _a: &burn::tensor::Tensor<2>,
        _b: Option<&burn::tensor::Tensor<2>>,
        _w: &burn::tensor::Tensor<1>,
        _eps: f32,
    ) -> Result<Option<(Option<burn::tensor::Tensor<2>>, burn::tensor::Tensor<2>)>> {
        Ok(None)
    }
}
