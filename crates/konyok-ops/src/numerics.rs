// SPDX-License-Identifier: Apache-2.0

//! Numerics profiles: which reference engine's rounding a kernel must reproduce.
//!
//! Strict correctness (owner rule 11-04) is measured against a *specific* oracle, and oracles round
//! differently. What the `GgmlCpu` profile must reproduce (llama.cpp-hh, verified in the source
//! 11-04; ARCHITECTURE.md §5.2 is the full table):
//! * quantised matmuls are `vec_dot(W, A)` with the activation first rounded to the weight format's
//!   `vec_dot_type` (`ggml-cpu.c` `type_traits_cpu`): **Q8_0** for Q2_0/PQ2_0/Q8_0, **F16** for F16
//!   weights, **BF16** for BF16 weights (bonsai's `ssm_alpha`/`ssm_beta`); see
//!   `konyok_quant::QuantFormat::ggml_cpu_vec_dot_type`;
//! * Q8_0 activation quantisation on x86 (`arch/x86/quants.c` `quantize_row_q8_0`):
//!   `id = 127/amax`, `q = round_half_even(x·id)` (`_mm256_round_ps(_MM_ROUND_NEAREST)`), `d = f16(amax/127)`
//!   — NOT `roundf(x/d)` (the generic C path, which ARM/no-AVX builds use);
//! * the golden build pins `GGML_LLAMAFILE=OFF` (llamafile_sgemm otherwise takes F32/F16/BF16/Q8_0
//!   matmuls) and records `-march`, `-fa`, `-ctk/-ctv f16`, threads, ubatch in each golden header;
//! * Hadamard is the dedicated FWHT op (`ggml_compute_forward_fwht`), not a matmul;
//! * GDN runs token by token (no chunking) and maps value head *i* to q/k head *i % n_k*;
//! * softmax / silu use the SIMD `ggml_v_expf`; CPU flash attention converts Q to F16; rms_norm sums
//!   in `ggml_float` (f64); the KV cache stores F16.
//!
//! `GgmlCuda`: MMVQ quantises activations to Q8_1; F16 KV; flash attention accumulates in half where
//! ggml's kernel does. Laya's torch reference (`TorchF32`) runs fp32 from F16 weights (no autocast on
//! CPU), SDPA attention, exact-erf GELU.
//!
//! A kernel states which profiles it reproduces with `KernelPlugin::reproduces`; `select` skips the
//! others. A profile's rounding can depend on the runtime as well (`GgmlCuda` is a CUDA order, and a
//! wgpu/Metal workgroup reduction does not sum in it), so selection asks
//! `KernelPlugin::reproduces_on(profile, caps)` — `NumericsProfile::reproduced_on` is the device-kind
//! half of that rule. Production may choose `F32` (fastest) once golden tests pass under the oracle's profile.
//! Whether the 2e-2 logit bar is reachable at all is measured first (oracle self-agreement spike,
//! task golden-bonsai) — never assumed.

use konyok_backend::{BackendCaps, DeviceKind};
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum NumericsProfile {
    /// Plain f32 accumulate, no emulated activation quantisation.
    F32,
    /// Reproduce ggml's CPU backend (Q8_0 activation quantisation for quantised matmuls, F16 KV).
    GgmlCpu,
    /// Reproduce ggml's CUDA backend (Q8_1 activations for MMVQ, F16 KV).
    GgmlCuda,
    /// Reproduce PyTorch fp32 CPU (Laya reference).
    TorchF32,
}

impl NumericsProfile {
    /// The ggml activation quant format emulated before *block-quantised* matmuls, if any. Plain
    /// F16/BF16 weights round the activation to their own type under the ggml profiles (see
    /// `QuantFormat::ggml_cpu_vec_dot_type`).
    pub const fn activation_quant(self) -> Option<&'static str> {
        match self {
            NumericsProfile::GgmlCpu => Some("q8_0"),
            NumericsProfile::GgmlCuda => Some("q8_1"),
            NumericsProfile::F32 | NumericsProfile::TorchF32 => None,
        }
    }

    /// Whether `caps`' runtime can deliver this profile's rounding at all. Every profile is
    /// device-independent except `GgmlCuda`, which is llama.cpp-hh's CUDA summation order and is
    /// only reproduced by a CUDA runtime (and by the CubeCL CPU runtime, bit-exactly — see
    /// `DeviceKind::reproduces_ggml_cuda_order`). Host (non-CubeCL) kernels ignore the device: they
    /// compute on the CPU whatever device holds the weights, so `KernelPlugin::reproduces_on` does
    /// not apply this to them.
    pub const fn reproduced_on(self, caps: &BackendCaps) -> bool {
        !matches!(self, NumericsProfile::GgmlCuda) || caps.kind.reproduces_ggml_cuda_order()
    }
}

/// `KONYOK_PLAIN_GEMV=exact` (alias `f64`, read once): the plain (F32 / F16 / BF16 weight) decode
/// GEMV keeps its exact accumulator (f64 where the runtime has it) on CUDA as well.
pub fn plain_gemv_exact() -> bool {
    static EXACT: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *EXACT.get_or_init(|| {
        matches!(
            crate::knobs::kernels::get().plain_gemv.as_deref(),
            Some("exact" | "f64")
        )
    })
}

/// Whether the plain decode GEMV (≤ 8 tokens) accumulates in f32 although the runtime has f64:
/// on CUDA (`runtime` = the CubeCL client's name) for unrounded activations (`round` false: the
/// `F32` / `TorchF32` profiles) unless [`plain_gemv_exact`] — `konyok_quant`'s
/// `plain::Accum::decode_for` and the GDN kernel's fused gate GEMV both follow it.
pub fn plain_decode_f32(runtime: &str, round: bool) -> bool {
    !plain_gemv_exact() && !round && runtime == "cuda"
}

/// How a weight format runs on a CUDA device under a numerics profile: the host ggml CUDA MMVQ
/// emulation, a CubeCL kernel of the `CubeQMatmul` family (the F32 class), or refusal.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum CudaClass {
    /// Host emulation of ggml CUDA's quantised mat-vec (`konyok_quant::cuda_emu`): the
    /// bit-identical `GgmlCuda` rounding, Q8_1 activations.
    Emulation,
    /// A CubeCL kernel of the `CubeQMatmul` family: exact weights times f32 activations, the F32
    /// class.
    Cube,
    /// No kernel covers the format: the caller refuses the model.
    Refuse,
}

/// The weight formats with a ggml CUDA MMVQ emulation (`konyok_quant::cuda_emu::CudaDot::of`):
/// the 2-bit affine codec (Q2_0 group 64, Prism PQ2_0 group 128) and Q8_0. The ids are the
/// format plugin ids (`QuantRegistry::get` keys); `konyok-ops` does not depend on `konyok-quant`,
/// so the emulation set is listed here and a format added to the registry belongs in it.
const CUDA_EMULATION_FORMATS: &[&str] = &["q2_0", "pq2_0", "q8_0"];

/// The weight formats a CubeCL quant matmul kernel covers: the k-quant and i-quant codecs
/// (`BlockCodec::KQuant`, run by the portable `cube::kq` GEMV/GEMM kernels) and the plain element
/// types (`CubePlainQMatmul`). None has a ggml dot emulation (`BlockCodec::has_ggml_dot` is false
/// for `KQuant`), so they run in the F32 class.
const CUDA_CUBE_FORMATS: &[&str] = &[
    "q4_k", "q5_k", "q6_k", "q2_k", "q3_k", "iq2_xxs", "iq2_xs", "iq2_s", "iq3_xxs", "iq3_s",
    "iq4_nl", "iq4_xs", "q4_0", "q4_1", "q5_0", "q5_1", "mxfp4", "f32", "f16", "bf16",
];

/// The class `format` (a quant-format plugin id) runs in under `numerics` on `caps`' device.
///
/// Under `GgmlCuda` on a CUDA device a weight splits three ways: a format with a ggml CUDA MMVQ
/// emulation (`konyok_quant::cuda_emu`: the 2-bit affine family Q2_0 / PQ2_0 and Q8_0) keeps it —
/// `Emulation`, the bit-identical ggml CUDA order; any other format a CubeCL quant matmul kernel
/// covers (the `BlockCodec::KQuant` k-/i-quants and the plain element types) runs as `Cube`, the
/// F32 class; a format with neither (reference decode only) is `Refuse`. `exact` (`F32`) numerics
/// and non-CUDA devices keep today's choice — the CubeCL kernels run on every device (CubeCL-CPU
/// reproduces the `GgmlCuda` order bit-exactly) — so those combinations classify by kernel
/// coverage alone: `Cube` for a covered format, `Refuse` for a format no plugin knows (the loader
/// refuses an unregistered GGUF type today as well).
pub fn cuda_weight_class(format: &str, numerics: NumericsProfile, caps: &BackendCaps) -> CudaClass {
    if matches!(numerics, NumericsProfile::GgmlCuda)
        && caps.kind == DeviceKind::Cuda
        && CUDA_EMULATION_FORMATS.contains(&format)
    {
        CudaClass::Emulation
    } else if CUDA_EMULATION_FORMATS.contains(&format) || CUDA_CUBE_FORMATS.contains(&format) {
        CudaClass::Cube
    } else {
        CudaClass::Refuse
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use konyok_backend::DeviceKind;

    fn caps(kind: DeviceKind) -> BackendCaps {
        BackendCaps {
            kind,
            ..BackendCaps::default()
        }
    }

    #[test]
    fn cuda_class_emulation_keeps_two_bit_and_q8() {
        let cuda_caps = caps(DeviceKind::Cuda);
        for format in ["q2_0", "pq2_0", "q8_0"] {
            assert_eq!(
                cuda_weight_class(format, NumericsProfile::GgmlCuda, &cuda_caps),
                CudaClass::Emulation
            );
        }
    }

    #[test]
    fn cuda_class_quant_and_iq_go_cube() {
        let cuda_caps = caps(DeviceKind::Cuda);
        for format in ["q4_k", "q5_k", "q6_k", "q3_k", "iq3_xxs", "iq4_xs"] {
            assert_eq!(
                cuda_weight_class(format, NumericsProfile::GgmlCuda, &cuda_caps),
                CudaClass::Cube
            );
        }
    }

    #[test]
    fn cuda_class_host_only_refuses() {
        let cuda_caps = caps(DeviceKind::Cuda);
        for format in ["fq4_0", "tq1_0", "not_a_format"] {
            assert_eq!(
                cuda_weight_class(format, NumericsProfile::GgmlCuda, &cuda_caps),
                CudaClass::Refuse
            );
        }
    }

    #[test]
    fn cuda_class_other_devices_unchanged() {
        for kind in [
            DeviceKind::Cpu,
            DeviceKind::Metal,
            DeviceKind::Vulkan,
            DeviceKind::Rocm,
        ] {
            let other_caps = caps(kind);
            for numerics in [
                NumericsProfile::F32,
                NumericsProfile::GgmlCpu,
                NumericsProfile::GgmlCuda,
                NumericsProfile::TorchF32,
            ] {
                for format in ["q8_0", "pq2_0", "q4_k", "iq4_xs", "f16"] {
                    assert_eq!(
                        cuda_weight_class(format, numerics, &other_caps),
                        CudaClass::Cube
                    );
                }
            }
        }
        let cuda_caps = caps(DeviceKind::Cuda);
        for format in ["q8_0", "pq2_0", "q4_k", "iq4_xs"] {
            assert_eq!(
                cuda_weight_class(format, NumericsProfile::F32, &cuda_caps),
                CudaClass::Cube
            );
        }
    }
}
