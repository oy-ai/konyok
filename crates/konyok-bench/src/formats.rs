// SPDX-License-Identifier: Apache-2.0

//! The weight formats the benches cover, their ggml block layouts (bytes only: the benches need
//! valid blocks, not a codec), and the real model shapes they run on.

use crate::Rng;
use half::f16;

/// A ggml block format.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Fmt {
    /// Prism PQ2_0 (llama.cpp-hh type 142): 128 × 2-bit, one f16 scale.
    Pq2_0,
    /// Q2_0 (upstream type 42): 64 × 2-bit, one f16 scale.
    Q2_0,
    Q8_0,
    Q4K,
    /// Q5_K (prefill GEMM only: not in [`Fmt::ALL`], which the GEMV benches walk).
    Q5K,
    Q6K,
    Iq3Xxs,
    Mxfp4,
    /// DeepSeek V4.1 Flash's other formats (the `#[konyok_kernel]` GEMVs' ggml column only: not in
    /// [`Fmt::ALL`]).
    Q3K,
    Iq2Xxs,
    Iq2Xs,
    Iq2S,
    Iq3S,
}

impl Fmt {
    pub const ALL: [Fmt; 7] = [
        Fmt::Pq2_0,
        Fmt::Q2_0,
        Fmt::Q8_0,
        Fmt::Q4K,
        Fmt::Q6K,
        Fmt::Iq3Xxs,
        Fmt::Mxfp4,
    ];

    /// Every format, the ones outside [`Fmt::ALL`] included (the ggml reference lookup).
    pub const EVERY: [Fmt; 13] = [
        Fmt::Pq2_0,
        Fmt::Q2_0,
        Fmt::Q8_0,
        Fmt::Q4K,
        Fmt::Q5K,
        Fmt::Q6K,
        Fmt::Iq3Xxs,
        Fmt::Mxfp4,
        Fmt::Q3K,
        Fmt::Iq2Xxs,
        Fmt::Iq2Xs,
        Fmt::Iq2S,
        Fmt::Iq3S,
    ];

    /// ggml's type name (`ggml_type_name`), as in `kernel_mul_mv_<name>_f32`.
    pub const fn ggml_name(self) -> &'static str {
        match self {
            Fmt::Pq2_0 => "pq2_0",
            Fmt::Q2_0 => "q2_0",
            Fmt::Q8_0 => "q8_0",
            Fmt::Q4K => "q4_K",
            Fmt::Q5K => "q5_K",
            Fmt::Q6K => "q6_K",
            Fmt::Iq3Xxs => "iq3_xxs",
            Fmt::Mxfp4 => "mxfp4",
            Fmt::Q3K => "q3_K",
            Fmt::Iq2Xxs => "iq2_xxs",
            Fmt::Iq2Xs => "iq2_xs",
            Fmt::Iq2S => "iq2_s",
            Fmt::Iq3S => "iq3_s",
        }
    }

    /// The suffix of llama.cpp's `N_R0_<X>` / `N_SG_<X>` (ggml-metal-impl.h).
    pub const fn ggml_upper(self) -> &'static str {
        match self {
            Fmt::Pq2_0 => "PQ2_0",
            Fmt::Q2_0 => "Q2_0",
            Fmt::Q8_0 => "Q8_0",
            Fmt::Q4K => "Q4_K",
            Fmt::Q5K => "Q5_K",
            Fmt::Q6K => "Q6_K",
            Fmt::Iq3Xxs => "IQ3_XXS",
            Fmt::Mxfp4 => "MXFP4",
            Fmt::Q3K => "Q3_K",
            Fmt::Iq2Xxs => "IQ2_XXS",
            Fmt::Iq2Xs => "IQ2_XS",
            Fmt::Iq2S => "IQ2_S",
            Fmt::Iq3S => "IQ3_S",
        }
    }

    /// hh's format id (`QuantRegistry`), where hh has one.
    pub const fn konyok_id(self) -> &'static str {
        match self {
            Fmt::Pq2_0 => "pq2_0",
            Fmt::Q2_0 => "q2_0",
            Fmt::Q8_0 => "q8_0",
            Fmt::Q4K => "q4_k",
            Fmt::Q5K => "q5_k",
            Fmt::Q6K => "q6_k",
            Fmt::Iq3Xxs => "iq3_xxs",
            Fmt::Mxfp4 => "mxfp4",
            Fmt::Q3K => "q3_k",
            Fmt::Iq2Xxs => "iq2_xxs",
            Fmt::Iq2Xs => "iq2_xs",
            Fmt::Iq2S => "iq2_s",
            Fmt::Iq3S => "iq3_s",
        }
    }

    pub const fn block_elems(self) -> usize {
        match self {
            Fmt::Pq2_0 => 128,
            Fmt::Q2_0 => 64,
            Fmt::Q8_0 | Fmt::Mxfp4 => 32,
            Fmt::Q4K
            | Fmt::Q5K
            | Fmt::Q6K
            | Fmt::Iq3Xxs
            | Fmt::Q3K
            | Fmt::Iq2Xxs
            | Fmt::Iq2Xs
            | Fmt::Iq2S
            | Fmt::Iq3S => 256,
        }
    }

    pub const fn block_bytes(self) -> usize {
        match self {
            Fmt::Pq2_0 => 34,
            Fmt::Q2_0 => 18,
            Fmt::Q8_0 => 34,
            Fmt::Q4K => 144,
            Fmt::Q5K => 176,
            Fmt::Q6K => 210,
            Fmt::Iq3Xxs => 98,
            Fmt::Mxfp4 => 17,
            Fmt::Q3K => 110,
            Fmt::Iq2Xxs => 66,
            Fmt::Iq2Xs => 74,
            Fmt::Iq2S => 82,
            Fmt::Iq3S => 110,
        }
    }

    pub const fn row_bytes(self, cols: usize) -> usize {
        cols / self.block_elems() * self.block_bytes()
    }

    /// `rows × cols` of random, well-formed blocks: random codes, scales small and finite (f16
    /// `d` / `dmin` in [0.001, 0.02], MXFP4's e8m0 exponent in [2^-9, 2^-3]).
    pub fn random_weight(self, rng: &mut Rng, rows: usize, cols: usize) -> Vec<u8> {
        let (be, bb) = (self.block_elems(), self.block_bytes());
        assert!(
            cols.is_multiple_of(be),
            "{self:?}: {cols} columns is not a multiple of {be}"
        );
        let mut out = vec![0u8; rows * cols / be * bb];
        rng.fill(&mut out);
        let scale = |rng: &mut Rng| f16::from_f32(0.001 + 0.019 * rng.unit()).to_le_bytes();
        for b in out.chunks_exact_mut(bb) {
            match self {
                Fmt::Pq2_0
                | Fmt::Q2_0
                | Fmt::Q8_0
                | Fmt::Iq3Xxs
                | Fmt::Iq2Xxs
                | Fmt::Iq2Xs
                | Fmt::Iq2S
                | Fmt::Iq3S => b[0..2].copy_from_slice(&scale(rng)),
                Fmt::Q4K | Fmt::Q5K => {
                    b[0..2].copy_from_slice(&scale(rng));
                    b[2..4].copy_from_slice(&scale(rng));
                }
                Fmt::Q6K => b[208..210].copy_from_slice(&scale(rng)),
                Fmt::Q3K => b[108..110].copy_from_slice(&scale(rng)),
                Fmt::Mxfp4 => b[0] = 118 + (rng.next_u64() % 7) as u8,
            }
        }
        out
    }
}

/// One weight of a real model.
#[derive(Debug, Clone, Copy)]
pub struct Shape {
    /// `model.site`, e.g. `qwen3-8b.ffn_up`.
    pub name: &'static str,
    pub rows: usize,
    pub cols: usize,
}

impl Shape {
    pub const fn new(name: &'static str, rows: usize, cols: usize) -> Shape {
        Shape { name, rows, cols }
    }
    /// The case label: `name rows×cols`.
    pub fn label(&self) -> String {
        format!("{} {}x{}", self.name, self.rows, self.cols)
    }
}

/// Decode GEMV shapes per format: the model each format is actually served as.
///
/// * bonsai-27B (Qwen3.5-27B arch, hidden 5120, ffn 17408): PQ2_0 is its quant, Q2_0 the upstream
///   group-64 twin.
/// * Qwen3-8B (hidden 4096, ffn 12288, 8 kv heads × 128): the Q4_K_M mix (Q4_K + Q6_K) and Q8_0.
/// * DeepSeek (hidden 7168, expert ffn 2048, dense ffn 18432): IQ3_XXS and MXFP4 experts.
pub fn gemv_shapes(f: Fmt) -> &'static [Shape] {
    const BONSAI: &[Shape] = &[
        Shape::new("bonsai-27b.ffn_up", 17408, 5120),
        Shape::new("bonsai-27b.ffn_down", 5120, 17408),
        Shape::new("bonsai-27b.attn_qkv", 10240, 5120),
        Shape::new("bonsai-27b.attn_k", 1024, 5120),
    ];
    const BONSAI_FFN: &[Shape] = &[
        Shape::new("bonsai-27b.ffn_up", 17408, 5120),
        Shape::new("bonsai-27b.ffn_down", 5120, 17408),
    ];
    const QWEN3_Q8: &[Shape] = &[
        Shape::new("qwen3-8b.ffn_up", 12288, 4096),
        Shape::new("qwen3-8b.ffn_down", 4096, 12288),
        Shape::new("qwen3-8b.attn_q", 4096, 4096),
        Shape::new("qwen3-8b.attn_k", 1024, 4096),
    ];
    const QWEN3_Q4K: &[Shape] = &[
        Shape::new("qwen3-8b.ffn_up", 12288, 4096),
        Shape::new("qwen3-8b.attn_q", 4096, 4096),
        Shape::new("qwen3-8b.attn_k", 1024, 4096),
    ];
    const QWEN3_Q6K: &[Shape] = &[
        Shape::new("qwen3-8b.ffn_down", 4096, 12288),
        Shape::new("qwen3-8b.attn_v", 1024, 4096),
    ];
    const DEEPSEEK: &[Shape] = &[
        Shape::new("deepseek.expert_up", 2048, 7168),
        Shape::new("deepseek.expert_down", 7168, 2048),
        Shape::new("deepseek.dense_up", 18432, 7168),
    ];
    match f {
        Fmt::Pq2_0 => BONSAI,
        Fmt::Q2_0 => BONSAI_FFN,
        Fmt::Q8_0 => QWEN3_Q8,
        Fmt::Q4K | Fmt::Q5K => QWEN3_Q4K,
        Fmt::Q6K => QWEN3_Q6K,
        Fmt::Iq3Xxs | Fmt::Mxfp4 | Fmt::Q3K | Fmt::Iq2Xxs | Fmt::Iq2Xs | Fmt::Iq2S | Fmt::Iq3S => {
            DEEPSEEK
        }
    }
}

/// Prefill GEMM shapes (bonsai-27B PQ2_0, the model the Metal prefill GEMM is tuned for).
pub const GEMM_SHAPES: &[Shape] = &[
    Shape::new("bonsai-27b.ffn_up", 17408, 5120),
    Shape::new("bonsai-27b.ffn_down", 5120, 17408),
    Shape::new("bonsai-27b.attn_qkv", 10240, 5120),
];

/// Prefill GEMM shapes for Q4_K: Qwen3-8B Q4_K_M (its ffn_up / attn_q are Q4_K) and the
/// bonsai-27B ffn_up shape the hand-written Metal GEMM tiles were tuned on.
pub const GEMM_SHAPES_Q4K: &[Shape] = &[
    Shape::new("qwen3-8b.ffn_up", 12288, 4096),
    Shape::new("qwen3-8b.attn_q", 4096, 4096),
    Shape::new("qwen3-8b.ffn_down", 4096, 12288),
    Shape::new("bonsai-27b.ffn_up", 17408, 5120),
];

/// Prefill tokens (llama-bench pp512).
pub const PREFILL_TOKENS: usize = 512;

/// One MoE expert matrix and its routing.
#[derive(Debug, Clone, Copy)]
pub struct MoeShape {
    pub fmt: Fmt,
    pub shape: Shape,
    /// Experts in the bank (fewer than the model where the bank would not fit comfortably; still
    /// far past the system-level cache).
    pub experts: usize,
    /// Experts per token.
    pub k: usize,
    /// Each slot has its own input row (a down projection) instead of all slots sharing one.
    pub x_per_slot: bool,
}

/// Decode MoE GEMV cases: Qwen3.6-35B-A3B (256 experts, 8 per token, hidden 2048, expert FFN 512;
/// Q8_0 and the Q4_K_M mix) and DeepSeek (8 per token, IQ3_XXS / MXFP4 experts; a 64-expert bank).
pub const MOE_GEMV: &[MoeShape] = &[
    MoeShape {
        fmt: Fmt::Q8_0,
        shape: Shape::new("qwen36-a3b.expert_up", 512, 2048),
        experts: 256,
        k: 8,
        x_per_slot: false,
    },
    MoeShape {
        fmt: Fmt::Q8_0,
        shape: Shape::new("qwen36-a3b.expert_down", 2048, 512),
        experts: 256,
        k: 8,
        x_per_slot: true,
    },
    MoeShape {
        fmt: Fmt::Q4K,
        shape: Shape::new("qwen36-a3b.expert_up", 512, 2048),
        experts: 256,
        k: 8,
        x_per_slot: false,
    },
    MoeShape {
        fmt: Fmt::Q6K,
        shape: Shape::new("qwen36-a3b.expert_down", 2048, 512),
        experts: 256,
        k: 8,
        x_per_slot: true,
    },
    MoeShape {
        fmt: Fmt::Iq3Xxs,
        shape: Shape::new("deepseek.expert_up", 2048, 7168),
        experts: 64,
        k: 8,
        x_per_slot: false,
    },
    MoeShape {
        fmt: Fmt::Mxfp4,
        shape: Shape::new("deepseek.expert_up", 2048, 7168),
        experts: 64,
        k: 8,
        x_per_slot: false,
    },
];

/// Prefill MoE GEMM cases (pp512, tokens spread evenly: 512·k/experts tokens per expert).
pub const MOE_GEMM: &[MoeShape] = &[MoeShape {
    fmt: Fmt::Q8_0,
    shape: Shape::new("qwen36-a3b.expert_up", 512, 2048),
    experts: 256,
    k: 8,
    x_per_slot: false,
}];

/// One attention decode case.
#[derive(Debug, Clone, Copy)]
pub struct AttnShape {
    pub name: &'static str,
    pub n_head: usize,
    pub n_head_kv: usize,
    pub head_dim: usize,
    /// Visible keys (context length).
    pub ctx: usize,
}

/// Attention decode cases: bonsai-27B's full-attention layers (24 × 256, 4 kv heads) and
/// Qwen3-8B (32 × 128, 8 kv heads) at short and long contexts.
pub const ATTN_DECODE: &[AttnShape] = &[
    AttnShape {
        name: "bonsai-27b",
        n_head: 24,
        n_head_kv: 4,
        head_dim: 256,
        ctx: 512,
    },
    AttnShape {
        name: "bonsai-27b",
        n_head: 24,
        n_head_kv: 4,
        head_dim: 256,
        ctx: 4096,
    },
    AttnShape {
        name: "bonsai-27b",
        n_head: 24,
        n_head_kv: 4,
        head_dim: 256,
        ctx: 16384,
    },
    AttnShape {
        name: "qwen3-8b",
        n_head: 32,
        n_head_kv: 8,
        head_dim: 128,
        ctx: 4096,
    },
];
