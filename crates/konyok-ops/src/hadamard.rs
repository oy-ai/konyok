// SPDX-License-Identifier: Apache-2.0

//! Block Walsh-Hadamard transform: the activation-side half of Prism's `prism.hadamard` weight
//! folding (bonsai). Before every folded matmul the fork applies, per row and per block of `block`
//! features, `x <- H_b(signs ⊙ perm(x))` with `H_b` the *normalised* Sylvester Walsh-Hadamard matrix
//! (`H[r][c] = (−1)^popcount(r & c) / √b`); after the token-embedding lookup it applies
//! `h = signs ⊙ H_b(z)` (llama.cpp-hh `src/llama-graph.cpp` `build_lora_mm`, `llama_mul_mat_hadamard`,
//! `src/llama-model.cpp` §prism.hadamard).
//!
//! *Which* tensors carry the transform is decided by the `prism_hadamard` weight-transform plugin
//! (`plugins/konyok-format-prism`), *where* it runs by `konyok_graph::Linear`; this module is the op itself:
//!
//! * [`fwht_blocks`]: in the op order of ggml's CPU FWHT (`ggml_compute_forward_fwht`, reached via
//!   `GGML_HINT_SRC0_IS_HADAMARD`): scale every element by `1/sqrtf(b)` first, then butterflies of
//!   width 1, 2, 4, … (`u + v`, `u − v`; the AVX2 passes' `fma(v, −1, u)` is exactly `u − v`), so it
//!   is bit-exact with the fork's CPU op;
//! * [`hadamard_matrix`] (the dense oracle) and [`hadamard_input`] / [`hadamard_after_lookup`]
//!   (permutation + signs + FWHT, the full transform) as references;
//! * the burn-tensor version is [`crate::tensor::fwht`] / [`crate::tensor::hadamard_input`].

use crate::reference::check_len;
use konyok_core::{Error, Result};

fn check_block(block: usize, len: usize) -> Result<()> {
    if block == 0 || !block.is_power_of_two() || !len.is_multiple_of(block) {
        return Err(Error::InvalidInput(format!(
            "fwht: block {block} must be a power of two dividing {len}"
        )));
    }
    Ok(())
}

/// In-place normalised fast Walsh-Hadamard transform of every `block`-sized chunk of `x`
/// (Sylvester ordering, scaled by `1/sqrt(block)` *before* the butterflies, as ggml does).
/// `block` must be a power of two dividing `x.len()`.
pub fn fwht_blocks(x: &mut [f32], block: usize) -> Result<()> {
    check_block(block, x.len())?;
    let scale = 1.0 / (block as f32).sqrt();
    for chunk in x.chunks_exact_mut(block) {
        for v in chunk.iter_mut() {
            *v *= scale;
        }
        let mut len = 1;
        while len < block {
            for i in (0..block).step_by(2 * len) {
                for j in i..i + len {
                    let u = chunk[j];
                    let v = chunk[j + len];
                    chunk[j] = u + v;
                    chunk[j + len] = u - v;
                }
            }
            len <<= 1;
        }
    }
    Ok(())
}

/// The dense normalised Sylvester Hadamard matrix `[block, block]`, row-major, exactly as the fork
/// builds `prism.hadamard.N` (`±1/sqrtf(block)` by the parity of `row & col`). Symmetric.
pub fn hadamard_matrix(block: usize) -> Result<Vec<f32>> {
    check_block(block, block)?;
    let n = block
        .checked_mul(block)
        .ok_or_else(|| Error::InvalidInput(format!("hadamard block {block} too large")))?;
    let scale = 1.0 / (block as f32).sqrt();
    let mut out = Vec::with_capacity(n);
    for r in 0..block {
        for c in 0..block {
            out.push(if (r & c).count_ones() % 2 == 1 {
                -scale
            } else {
                scale
            });
        }
    }
    Ok(out)
}

/// The fork's grouped permutation of one row (`build_lora_mm`, `perm_rep > 1`): the tiled feature
/// order `[hd, nk, rep]` (ggml `ne` order, `hd` fastest) becomes the grouped order `[hd, rep, nk]`:
/// `out[d + hd·(r + rep·k)] = in[d + hd·(k + nk·r)]`.
pub fn grouped_perm_row(
    x: &[f32],
    (hd, nk, rep): (usize, usize, usize),
    out: &mut [f32],
) -> Result<()> {
    let n = hd
        .checked_mul(nk)
        .and_then(|v| v.checked_mul(rep))
        .ok_or_else(|| Error::InvalidInput("grouped permutation overflows".into()))?;
    check_len("grouped permutation input", x.len(), n)?;
    check_len("grouped permutation output", out.len(), n)?;
    for k in 0..nk {
        for r in 0..rep {
            let dst = hd * (r + rep * k);
            let src = hd * (k + nk * r);
            out[dst..dst + hd].copy_from_slice(&x[src..src + hd]);
        }
    }
    Ok(())
}

/// Reference of the full input transform over rows of width `n`: grouped permutation (when given and
/// `rep > 1`), element-wise signs (when given, length `n`), then [`fwht_blocks`]. In place.
pub fn hadamard_input(
    x: &mut [f32],
    n: usize,
    block: usize,
    signs: Option<&[f32]>,
    grouped_perm: Option<(usize, usize, usize)>,
) -> Result<()> {
    crate::reference::check_rows("hadamard input", x.len(), n)?;
    check_block(block, n)?;
    if let Some(s) = signs {
        check_len("hadamard signs", s.len(), n)?;
    }
    let mut tmp = vec![0.0f32; n];
    for row in x.chunks_exact_mut(n) {
        if let Some(p) = grouped_perm.filter(|p| p.2 > 1) {
            grouped_perm_row(row, p, &mut tmp)?;
            row.copy_from_slice(&tmp);
        }
        if let Some(s) = signs {
            for (v, &sg) in row.iter_mut().zip(s) {
                *v *= sg;
            }
        }
        fwht_blocks(row, block)?;
    }
    Ok(())
}

/// Reference of the transform after an embedding lookup over rows of width `n`: `h = signs ⊙ H(z)`.
pub fn hadamard_after_lookup(
    x: &mut [f32],
    n: usize,
    block: usize,
    signs: Option<&[f32]>,
) -> Result<()> {
    crate::reference::check_rows("hadamard after lookup", x.len(), n)?;
    check_block(block, n)?;
    if let Some(s) = signs {
        check_len("hadamard signs", s.len(), n)?;
    }
    for row in x.chunks_exact_mut(n) {
        fwht_blocks(row, block)?;
        if let Some(s) = signs {
            for (v, &sg) in row.iter_mut().zip(s) {
                *v *= sg;
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fwht_is_an_involution() {
        let orig: Vec<f32> = (0..16).map(|i| (i as f32 * 0.37).sin()).collect();
        let mut x = orig.clone();
        fwht_blocks(&mut x, 8).unwrap();
        fwht_blocks(&mut x, 8).unwrap();
        for (a, b) in x.iter().zip(&orig) {
            assert!((a - b).abs() < 1e-5);
        }
        assert!(fwht_blocks(&mut x, 6).is_err());
        assert!(fwht_blocks(&mut x, 0).is_err());
        assert!(fwht_blocks(&mut x, 32).is_err());
    }

    #[test]
    fn fwht_of_unit_vector_is_flat() {
        let mut x = vec![0.0f32; 4];
        x[0] = 1.0;
        fwht_blocks(&mut x, 4).unwrap();
        assert!(x.iter().all(|v| (v - 0.5).abs() < 1e-6));
    }

    #[test]
    fn grouped_permutation_regroups_heads() {
        let x = [0.0f32, 1.0, 2.0, 3.0, 4.0, 5.0];
        let mut out = [0.0f32; 6];
        grouped_perm_row(&x, (1, 2, 3), &mut out).unwrap();
        assert_eq!(out, [0.0, 2.0, 4.0, 1.0, 3.0, 5.0]);
        assert!(grouped_perm_row(&x, (1, 2, 2), &mut out).is_err());
    }

    #[test]
    fn bad_shapes_are_errors() {
        let mut x = vec![0.0f32; 12];
        assert!(hadamard_input(&mut x, 12, 8, None, None).is_err());
        assert!(hadamard_input(&mut x, 8, 8, None, None).is_err());
        assert!(hadamard_input(&mut x, 4, 4, Some(&[1.0; 3]), None).is_err());
        assert!(hadamard_after_lookup(&mut x, 6, 4, None).is_err());
        assert!(hadamard_matrix(3).is_err());
    }
}
