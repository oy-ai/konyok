// SPDX-License-Identifier: Apache-2.0

//! CONTRACT (O; H tasks never edit this file). Every bound the MDF pipeline enforces (2.6 V1–V4).
//! An MDF from a GGUF is hostile input: each limit is checked before the work it bounds.

/// Resource limits. [`Limits::default`] is the normative profile of `docs/mdf.md`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Limits {
    /// YAML text bytes (V1).
    pub max_bytes: usize,
    /// YAML nesting depth: every open sequence or mapping counts 1; a top-level scalar is depth 0,
    /// a top-level map is depth 1 (V1).
    pub max_depth: usize,
    /// Bytes of one expression's source text (2.1 `Expr`).
    pub max_expr_bytes: usize,
    /// Nesting depth of a parsed expression tree: a literal or name is 1, `a+b` is 2 (2.1 `Expr`).
    pub max_expr_depth: usize,
    /// Bytes of an expanded template (2.1 `Tmpl`).
    pub max_tmpl_bytes: usize,
    /// Flat nodes after expansion (V4).
    pub max_nodes: usize,
    /// Nesting of `use` (V4).
    pub max_use_depth: usize,
    /// Layer count (V3; = `konyok_loader::arch::MAX_LAYERS`).
    pub max_layers: usize,
    /// Default upper bound of an integer hparam without `max` (V3: dims ≤ 2^20).
    pub max_dim: i64,
    /// Elements of one metadata array an hparam may read (V3).
    pub max_list: usize,
    /// Elements of a metadata array an hparam with an explicit `len: [lo, hi]` may read: such an
    /// hparam's cap is `hi`, which must be ≤ this (V3; a token map: deepseek41 `engram.token_map`).
    pub max_map: usize,
    /// Most draft tokens per verify (`spec.n_max`; a verify is 1 + drafts ≤ 8 rows).
    pub max_draft: u32,
    /// Most decoded pixels of one image (`preprocess`, §2.9: 2^28).
    pub max_pixels: u64,
    /// Most tiles of a `tiles` plan (§2.9: 64).
    pub max_tiles: u32,
    /// Most image tokens of one image (`preprocess.max_tokens` default and bound).
    pub max_image_tokens: u64,
}

impl Limits {
    pub const DEFAULT: Limits = Limits {
        max_bytes: 1 << 20,
        max_depth: 32,
        max_expr_bytes: 256,
        max_expr_depth: 16,
        max_tmpl_bytes: 256,
        max_nodes: 65_536,
        max_use_depth: 8,
        max_layers: konyok_loader::arch::MAX_LAYERS,
        max_dim: 1 << 20,
        max_list: 1 << 16,
        max_map: 1 << 20,
        max_draft: 7,
        max_pixels: 1 << 28,
        max_tiles: 64,
        max_image_tokens: 1 << 14,
    };
}

impl Default for Limits {
    fn default() -> Self {
        Self::DEFAULT
    }
}
