// SPDX-License-Identifier: Apache-2.0

//! Weight-transform plugins: metadata-driven, per-tensor transforms that are not part of any
//! architecture (they are properties of how a *checkpoint* was produced).
//!
//! This module holds only the generic machinery ([`InputTransform`], [`WeightTransform`],
//! [`TransformRegistry`], [`plan_all`]). Concrete transforms are plugins: Prism's Hadamard folding
//! (`prism.hadamard.*` in the bonsai GGUF) lives in `plugins/konyok-format-prism` together with the
//! Prism PQ2_0 format, so no core crate knows about any checkpoint vendor (L5).
//!
//! A plan needs the checkpoint's metadata *and* its tensor shapes (e.g. which sign vector applies is
//! decided by a weight's input width), so plugins receive the whole [`WeightSource`]; they read
//! shapes through [`WeightSource::tensor`], which is zero-copy.
//!
//! The graph layer (`konyok_graph::linear`) applies [`InputTransform`]s generically.

use crate::source::{Metadata, WeightSource};
use konyok_core::{Error, Plugin, Result, declare_registry};
use std::collections::BTreeMap;

/// A transform applied to the *input activation* of a matmul (or to the output of a lookup).
///
/// **Order is pinned by the oracle** (ARCHITECTURE.md §5.4, unit test
/// `order_matches_the_fork`): before a folded matmul it is permutation → signs → Hadamard
/// (llama.cpp-hh `src/llama-graph.cpp` `build_lora_mm` L1561-1572); after an embedding lookup it is
/// Hadamard → signs, no permutation (`src/llama-graph.cpp` L2428-2434). [`apply_reference`]
/// (InputTransform::apply_reference) is the executable spec every implementation is tested against.
#[derive(Debug, Clone, PartialEq)]
pub enum InputTransform {
    /// `x <- H_block(signs ⊙ perm(x))` before `x · Wᵀ` (permutation first, then signs, then H).
    Hadamard {
        block: usize,
        /// ±1 per input element, when `sign_mode = explicit`.
        signs: Option<Vec<f32>>,
        /// `(head_dim, n_k, rep)` regrouping of the input features, when `gdn_v_grouped` applies.
        grouped_perm: Option<(usize, usize, usize)>,
    },
    /// Apply the inverse transform to looked-up rows (`token_embd`): `h = signs ⊙ H_block(z)`
    /// (llama.cpp-hh `llama-graph.cpp` token-embedding path: the Hadamard first, then the signs of
    /// the row width when `sign_mode = explicit`).
    InverseHadamardAfterLookup {
        block: usize,
        /// ±1 per row element, when `sign_mode = explicit`.
        signs: Option<Vec<f32>>,
    },
}

impl InputTransform {
    /// Executable spec: apply the transform to one row `x` (`n` features) on the host, in the
    /// fork's order, with the dense normalised Sylvester matrix
    /// (`H[r][c] = ±1/sqrt(block)` by the parity of `r & c`, `src/llama-model.cpp` L2022-2034).
    /// O(n·block): for tests and as the oracle of faster implementations (`konyok_graph::transform`).
    ///
    /// Permutation (`grouped_perm = (hd, nk, rep)`, only when `rep > 1`; tiled `[hd, nk, rep]` →
    /// grouped `[hd, rep, nk]`, ggml `ne` order, `hd` fastest, `src/llama-graph.cpp` L1561-1567):
    /// `out[i + hd·(j + rep·k)] = in[i + hd·(k + nk·j)]`.
    pub fn apply_reference(&self, x: &mut [f32]) -> Result<()> {
        let n = x.len();
        let (block, signs) = match self {
            InputTransform::Hadamard { block, signs, .. }
            | InputTransform::InverseHadamardAfterLookup { block, signs } => (*block, signs),
        };
        if block == 0 || !block.is_power_of_two() || n == 0 || !n.is_multiple_of(block) {
            return Err(Error::InvalidInput(format!(
                "hadamard block {block} must be a power of two dividing {n}"
            )));
        }
        if let Some(s) = signs
            && s.len() != n
        {
            return Err(Error::InvalidInput(format!(
                "hadamard signs: {} entries for {n} features",
                s.len()
            )));
        }
        let apply_signs = |x: &mut [f32]| {
            if let Some(s) = signs {
                for (v, s) in x.iter_mut().zip(s) {
                    *v *= *s;
                }
            }
        };
        let rotate = |x: &mut [f32]| {
            let scale = 1.0 / (block as f32).sqrt();
            for chunk in x.chunks_exact_mut(block) {
                let src = chunk.to_vec();
                for (r, out) in chunk.iter_mut().enumerate() {
                    let mut acc = 0.0f32;
                    for (c, v) in src.iter().enumerate() {
                        if (r & c).count_ones() % 2 == 1 {
                            acc -= v;
                        } else {
                            acc += v;
                        }
                    }
                    *out = acc * scale;
                }
            }
        };
        match self {
            InputTransform::Hadamard { grouped_perm, .. } => {
                if let Some((hd, nk, rep)) = *grouped_perm
                    && rep > 1
                {
                    if hd.checked_mul(nk).and_then(|v| v.checked_mul(rep)) != Some(n) {
                        return Err(Error::InvalidInput(format!(
                            "grouped permutation ({hd}, {nk}, {rep}) does not cover {n} features"
                        )));
                    }
                    let src = x.to_vec();
                    for j in 0..rep {
                        for k in 0..nk {
                            let s = hd * (k + nk * j);
                            let d = hd * (j + rep * k);
                            x[d..d + hd].copy_from_slice(&src[s..s + hd]);
                        }
                    }
                }
                apply_signs(x);
                rotate(x);
            }
            InputTransform::InverseHadamardAfterLookup { .. } => {
                rotate(x);
                apply_signs(x);
            }
        }
        Ok(())
    }
}

/// A weight-transform plugin.
pub trait WeightTransform: Plugin {
    /// Whether `meta` carries this transform.
    fn detect(&self, meta: &Metadata) -> bool;

    /// Tensor name -> transform, validated against the source's tensors (unknown versions/modes,
    /// missing tensors and shape mismatches are errors).
    fn plan(&self, source: &dyn WeightSource) -> Result<BTreeMap<String, InputTransform>>;
}

declare_registry!(
    /// Every compiled-in weight transform.
    pub TransformRegistry => dyn WeightTransform
);

/// All transforms that apply to `source`, merged; two plugins claiming one tensor is an error.
pub fn plan_all(source: &dyn WeightSource) -> Result<BTreeMap<String, InputTransform>> {
    let mut out = BTreeMap::new();
    for t in TransformRegistry::all() {
        if t.detect(source.metadata()) {
            for (name, tr) in t.plan(source)? {
                if out.insert(name.clone(), tr).is_some() {
                    return Err(Error::Format(format!(
                        "tensor {name:?} has two input transforms"
                    )));
                }
            }
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Pins the oracle's order (ARCHITECTURE.md §5.4). Hand values, block 2 (H = [[1,1],[1,-1]]/√2),
    /// so a builder applying signs before the permutation, or signs before H after a lookup, fails.
    ///
    /// - Folded matmul, permutation (hd = 1, nk = 2, rep = 2) `[a, b, c, d]` to `[a, c, b, d]`:
    ///   `[1, 3, 2, 4]`; signs: `[1, -3, 2, 4]`; H: `[(1-3)r, (1+3)r, 6r, -2r]`. Signs before the
    ///   permutation would give `[1, 3, -2, 4]`, then `[4r, -2r, 2r, -6r]`.
    /// - After a lookup, H: `[4r, -2r]`; signs: `[-4r, -2r]`. Signs first would give `[2r, -4r]`.
    #[test]
    fn order_matches_the_fork() {
        let r = std::f32::consts::FRAC_1_SQRT_2;
        let t = InputTransform::Hadamard {
            block: 2,
            signs: Some(vec![1.0, -1.0, 1.0, 1.0]),
            grouped_perm: Some((1, 2, 2)),
        };
        let mut x = [1.0f32, 2.0, 3.0, 4.0];
        t.apply_reference(&mut x).unwrap();
        let want = [-2.0 * r, 4.0 * r, 6.0 * r, -2.0 * r];
        for (g, w) in x.iter().zip(&want) {
            assert!((g - w).abs() < 1e-6, "{x:?} vs {want:?}");
        }

        let t = InputTransform::InverseHadamardAfterLookup {
            block: 2,
            signs: Some(vec![-1.0, 1.0]),
        };
        let mut x = [1.0f32, 3.0];
        t.apply_reference(&mut x).unwrap();
        assert!(
            (x[0] + 4.0 * r).abs() < 1e-6 && (x[1] + 2.0 * r).abs() < 1e-6,
            "{x:?}"
        );
    }

    #[test]
    fn reference_rejects_bad_shapes() {
        let t = InputTransform::Hadamard {
            block: 4,
            signs: None,
            grouped_perm: Some((1, 3, 2)),
        };
        assert!(t.apply_reference(&mut [0.0; 6]).is_err());
        assert!(t.apply_reference(&mut [0.0; 8]).is_err());
        let t = InputTransform::InverseHadamardAfterLookup {
            block: 4,
            signs: Some(vec![1.0; 3]),
        };
        assert!(t.apply_reference(&mut [0.0; 4]).is_err());
    }
}
