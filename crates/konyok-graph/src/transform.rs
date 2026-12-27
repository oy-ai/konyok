// SPDX-License-Identifier: Apache-2.0

//! Executing [`InputTransform`]s on activations (generic: no architecture or checkpoint vendor is
//! named here; *which* tensors carry a transform is decided by weight-transform plugins).
//!
//! Semantics, from llama.cpp-hh `src/llama-graph.cpp` (`build_lora_mm` and the token-embedding path)
//! and `src/llama-model.cpp` (rotation / sign / permutation set-up):
//!
//! * before a folded matmul ([`InputTransform::Hadamard`]), per row of `x` (`n` input features):
//!   1. permutation (`grouped_perm = (hd, nk, rep)`, applied only when `rep > 1`): the tiled feature
//!      order `[hd, nk, rep]` (ggml `ne` order, `hd` fastest) becomes the grouped order
//!      `[hd, rep, nk]`: `out[i + hd·(j + rep·k)] = in[i + hd·(k + nk·j)]` for `i < hd, k < nk, j < rep`;
//!   2. element-wise signs (`signs`, length `n`, ±1);
//!   3. the normalised Sylvester Walsh-Hadamard transform of every `block` features
//!      (`H[r][c] = (−1)^popcount(r & c) / √block`).
//! * after an embedding lookup ([`InputTransform::InverseHadamardAfterLookup`]): the Hadamard first,
//!   then the signs (`h = s ⊙ (H z)`); no permutation.
//!
//! The executable spec of this order is `InputTransform::apply_reference` (konyok-loader); both
//! executions are tested against it.
//!
//! Two executions, chosen per model at load time ([`HadamardExec`]):
//! * [`HadamardExec::Host`]: the row is brought to the host and transformed with
//!   [`konyok_ops::hadamard::fwht_blocks`] — the op order of ggml's CPU FWHT op
//!   (`ggml_compute_forward_fwht`, reached via `GGML_HINT_SRC0_IS_HADAMARD`). Required under the
//!   `GgmlCpu` profile and the natural choice on host backends (Flex), where it is one pass;
//! * [`HadamardExec::Dense`]: on the device, `x_blocks · H` with the dense normalised matrix (H is
//!   symmetric) — the fork's `llama_mul_mat_hadamard` as a plain matmul, as its GPU backends run it.
//!   One matmul instead of `log2(block)` butterfly passes; the matrix is shared per block size
//!   through [`HadamardMatrices`]. On a CubeCL device (no autodiff) the whole transform —
//!   permutation, signs and the FWHT in the host path's order — is ONE fused kernel instead
//!   (`konyok_ops::tensor::hadamard_fused`, bit-exact with `Host`; `KONYOK_UNFUSED=1` restores the matmul).

use burn::tensor::{Device, Tensor, TensorData};
use konyok_core::{Error, Result};
use konyok_loader::transform::InputTransform;
use konyok_ops::{KernelCtx, NumericsProfile};
use std::collections::BTreeMap;

/// How a Hadamard transform is executed (see the module docs).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum HadamardExec {
    /// Host FWHT via `konyok_ops::hadamard::fwht_blocks` (ggml CPU op order).
    Host,
    /// Device matmul with the dense normalised Hadamard matrix.
    Dense,
}

impl HadamardExec {
    /// The default for a kernel context: `Host` when the numerics must reproduce ggml's CPU FWHT or
    /// the device has no CubeCL runtime (Flex: host memory anyway), `Dense` otherwise.
    pub fn for_ctx(ctx: &KernelCtx) -> HadamardExec {
        if ctx.numerics == NumericsProfile::GgmlCpu || !ctx.caps.cubecl_kernels {
            HadamardExec::Host
        } else {
            HadamardExec::Dense
        }
    }
}

/// Dense normalised Hadamard matrices on one device, one per block size, shared by every `Linear`
/// of a model (a 1024-block matrix is 4 MiB; burn tensor clones share the buffer).
#[derive(Debug, Clone)]
pub struct HadamardMatrices {
    device: Device,
    by_block: BTreeMap<usize, Tensor<2>>,
}

impl HadamardMatrices {
    pub fn new(device: &Device) -> HadamardMatrices {
        HadamardMatrices {
            device: device.clone(),
            by_block: BTreeMap::new(),
        }
    }

    /// The `[block, block]` matrix (built on first use).
    pub fn get(&mut self, block: usize) -> Result<Tensor<2>> {
        check_block(block)?;
        if let Some(h) = self.by_block.get(&block) {
            return Ok(h.clone());
        }
        let h = Tensor::<2>::from_data(
            TensorData::new(hadamard_matrix(block)?, [block, block]),
            &self.device,
        );
        self.by_block.insert(block, h.clone());
        Ok(h)
    }
}

/// The normalised Sylvester Hadamard matrix, row-major, exactly as the fork builds `prism.hadamard.N`
/// (`±1/sqrtf(block)` by the parity of `row & col`).
pub fn hadamard_matrix(block: usize) -> Result<Vec<f32>> {
    check_block(block)?;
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

fn check_block(block: usize) -> Result<()> {
    if block == 0 || !block.is_power_of_two() {
        return Err(Error::InvalidInput(format!(
            "hadamard block {block} is not a power of two"
        )));
    }
    Ok(())
}

/// Validate `t` against an activation of `n` features (before any burn call).
pub fn validate_transform(t: &InputTransform, n: usize) -> Result<()> {
    let (block, signs, perm) = match t {
        InputTransform::Hadamard {
            block,
            signs,
            grouped_perm,
        } => (*block, signs.as_deref(), *grouped_perm),
        InputTransform::InverseHadamardAfterLookup { block, signs } => {
            (*block, signs.as_deref(), None)
        }
    };
    check_block(block)?;
    if n == 0 || !n.is_multiple_of(block) {
        return Err(Error::InvalidInput(format!(
            "hadamard block {block} does not divide {n} features"
        )));
    }
    if let Some(s) = signs {
        if s.len() != n {
            return Err(Error::InvalidInput(format!(
                "hadamard signs have {} entries for {n} features",
                s.len()
            )));
        }
        if let Some(bad) = s.iter().find(|v| v.abs() != 1.0) {
            return Err(Error::InvalidInput(format!(
                "hadamard sign {bad} is not ±1"
            )));
        }
    }
    if let Some((hd, nk, rep)) = perm {
        let prod = hd.checked_mul(nk).and_then(|v| v.checked_mul(rep));
        if prod != Some(n) || hd == 0 || nk == 0 || rep == 0 {
            return Err(Error::InvalidInput(format!(
                "grouped permutation ({hd}, {nk}, {rep}) does not cover {n} features"
            )));
        }
    }
    Ok(())
}

/// Device-side parts of a transform, prepared once per `Linear` / `Embedding`.
#[derive(Debug, Clone)]
pub(crate) struct PreparedTransform {
    pub(crate) exec: HadamardExec,
    /// `[n]` signs on the device (`Dense` only).
    pub(crate) signs: Option<Tensor<1>>,
    /// `[block, block]` (`Dense` only).
    pub(crate) matrix: Option<Tensor<2>>,
}

impl PreparedTransform {
    pub(crate) fn new(
        t: &InputTransform,
        n: usize,
        exec: HadamardExec,
        mats: &mut HadamardMatrices,
    ) -> Result<PreparedTransform> {
        validate_transform(t, n)?;
        if exec == HadamardExec::Host {
            return Ok(PreparedTransform {
                exec,
                signs: None,
                matrix: None,
            });
        }
        let (block, signs) = match t {
            InputTransform::Hadamard { block, signs, .. }
            | InputTransform::InverseHadamardAfterLookup { block, signs } => (*block, signs),
        };
        let signs = signs
            .as_ref()
            .map(|s| Tensor::<1>::from_data(TensorData::new(s.clone(), [n]), &mats.device));
        Ok(PreparedTransform {
            exec,
            signs,
            matrix: Some(mats.get(block)?),
        })
    }
}

/// The tiled → grouped permutation of one row (`src`, `dst` of length `hd·nk·rep`).
fn permute_row(src: &[f32], dst: &mut [f32], hd: usize, nk: usize, rep: usize) {
    for j in 0..rep {
        for k in 0..nk {
            let s = hd * (k + nk * j);
            let d = hd * (j + rep * k);
            dst[d..d + hd].copy_from_slice(&src[s..s + hd]);
        }
    }
}

/// Apply `t` to `x` (`[tokens, n]`) on the host, in the oracle's order.
pub fn apply_host(x: Tensor<2>, t: &InputTransform) -> Result<Tensor<2>> {
    let [tokens, n] = x.dims();
    validate_transform(t, n)?;
    let device = x.device();
    let mut v = x
        .into_data()
        .convert::<f32>()
        .try_into_vec::<f32>()
        .map_err(|e| Error::Internal(format!("hadamard: reading activation: {e:?}")))?;
    match t {
        InputTransform::Hadamard {
            block,
            signs,
            grouped_perm,
        } => {
            if let Some((hd, nk, rep)) = *grouped_perm
                && rep > 1
            {
                let mut tmp = vec![0.0f32; n];
                for row in v.chunks_exact_mut(n) {
                    permute_row(row, &mut tmp, hd, nk, rep);
                    row.copy_from_slice(&tmp);
                }
            }
            if let Some(s) = signs {
                for row in v.chunks_exact_mut(n) {
                    for (a, b) in row.iter_mut().zip(s) {
                        *a *= *b;
                    }
                }
            }
            konyok_ops::hadamard::fwht_blocks(&mut v, *block)?;
        }
        InputTransform::InverseHadamardAfterLookup { block, signs } => {
            konyok_ops::hadamard::fwht_blocks(&mut v, *block)?;
            if let Some(s) = signs {
                for row in v.chunks_exact_mut(n) {
                    for (a, b) in row.iter_mut().zip(s) {
                        *a *= *b;
                    }
                }
            }
        }
    }
    Ok(Tensor::<2>::from_data(
        TensorData::new(v, [tokens, n]),
        &device,
    ))
}

/// Apply a prepared transform to `x` (`[tokens, n]`, `n` validated at preparation).
pub(crate) fn apply(x: Tensor<2>, t: &InputTransform, p: &PreparedTransform) -> Result<Tensor<2>> {
    let [tokens, n] = x.dims();
    if p.exec == HadamardExec::Host {
        return apply_host(x, t);
    }
    validate_transform(t, n)?;
    let (block, perm, inverse) = match t {
        InputTransform::Hadamard {
            block,
            grouped_perm,
            ..
        } => (*block, *grouped_perm, false),
        InputTransform::InverseHadamardAfterLookup { block, .. } => (*block, None, true),
    };
    if let Some(y) = konyok_ops::tensor::hadamard_fused(&x, p.signs.as_ref(), block, perm, inverse)?
    {
        return Ok(y);
    }
    let matrix = p
        .matrix
        .clone()
        .ok_or_else(|| Error::Internal("dense hadamard without its matrix".into()))?;
    let block = matrix.dims()[0];
    let rotate = |x: Tensor<2>| -> Tensor<2> {
        x.reshape([tokens * (n / block), block])
            .matmul(matrix.clone())
            .reshape([tokens, n])
    };
    let signed = |x: Tensor<2>| -> Tensor<2> {
        match &p.signs {
            Some(s) => x * s.clone().unsqueeze::<2>(),
            None => x,
        }
    };
    Ok(match t {
        InputTransform::Hadamard { grouped_perm, .. } => {
            let x = match *grouped_perm {
                Some((hd, nk, rep)) if rep > 1 => x
                    .reshape([tokens, rep, nk, hd])
                    .swap_dims(1, 2)
                    .reshape([tokens, n]),
                _ => x,
            };
            rotate(signed(x))
        }
        InputTransform::InverseHadamardAfterLookup { .. } => signed(rotate(x)),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn dev() -> Device {
        konyok_backend::open(&"flex".parse().unwrap()).unwrap()
    }

    #[test]
    fn matrix_matches_fwht_of_basis() {
        let h = hadamard_matrix(8).unwrap();
        for c in 0..8 {
            let mut e = vec![0.0f32; 8];
            e[c] = 1.0;
            konyok_ops::hadamard::fwht_blocks(&mut e, 8).unwrap();
            for r in 0..8 {
                assert_eq!(e[r], h[r * 8 + c]);
            }
        }
        assert!(hadamard_matrix(6).is_err());
    }

    #[test]
    fn permutation_matches_ggml_permute() {
        let (hd, nk, rep) = (2, 3, 2);
        let src: Vec<f32> = (0..12).map(|v| v as f32).collect();
        let mut dst = vec![0.0; 12];
        permute_row(&src, &mut dst, hd, nk, rep);
        for i in 0..hd {
            for k in 0..nk {
                for j in 0..rep {
                    assert_eq!(dst[i + hd * (j + rep * k)], src[i + hd * (k + nk * j)]);
                }
            }
        }
        let d = dev();
        let x = Tensor::<2>::from_data(TensorData::new(src.clone(), [1, 12]), &d);
        let got = x
            .reshape([1, rep, nk, hd])
            .swap_dims(1, 2)
            .reshape([1, 12])
            .into_data()
            .try_into_vec::<f32>()
            .unwrap();
        assert_eq!(got, dst);
    }

    #[test]
    fn host_and_dense_agree() {
        let d = dev();
        let n = 32;
        let signs: Vec<f32> = (0..n)
            .map(|i| if i % 3 == 0 { -1.0 } else { 1.0 })
            .collect();
        let t = InputTransform::Hadamard {
            block: 8,
            signs: Some(signs.clone()),
            grouped_perm: Some((4, 2, 4)),
        };
        let xs: Vec<f32> = (0..2 * n).map(|i| (i as f32 * 0.71).sin()).collect();
        let x = Tensor::<2>::from_data(TensorData::new(xs.clone(), [2, n]), &d);
        let host = apply_host(x.clone(), &t)
            .unwrap()
            .into_data()
            .try_into_vec::<f32>()
            .unwrap();
        let mut mats = HadamardMatrices::new(&d);
        let p = PreparedTransform::new(&t, n, HadamardExec::Dense, &mut mats).unwrap();
        let dense = apply(x, &t, &p)
            .unwrap()
            .into_data()
            .try_into_vec::<f32>()
            .unwrap();
        for (a, b) in host.iter().zip(&dense) {
            assert!((a - b).abs() < 1e-5, "{a} vs {b}");
        }
        let fwd = InputTransform::Hadamard {
            block: 8,
            signs: Some(signs.clone()),
            grouped_perm: None,
        };
        let inv = InputTransform::InverseHadamardAfterLookup {
            block: 8,
            signs: Some(signs),
        };
        let x = Tensor::<2>::from_data(TensorData::new(xs.clone(), [2, n]), &d);
        let back = apply_host(apply_host(x, &fwd).unwrap(), &inv)
            .unwrap()
            .into_data()
            .try_into_vec::<f32>()
            .unwrap();
        for (a, b) in back.iter().zip(&xs) {
            assert!((a - b).abs() < 1e-5);
        }
    }

    #[test]
    fn host_and_dense_match_the_loader_reference() {
        let d = dev();
        let n = 64;
        let signs: Vec<f32> = (0..n).map(|i| if i % 5 < 2 { -1.0 } else { 1.0 }).collect();
        let xs: Vec<f32> = (0..3 * n).map(|i| (i as f32 * 0.37).cos()).collect();
        for t in [
            InputTransform::Hadamard {
                block: 16,
                signs: Some(signs.clone()),
                grouped_perm: Some((4, 2, 8)),
            },
            InputTransform::InverseHadamardAfterLookup {
                block: 32,
                signs: Some(signs.clone()),
            },
        ] {
            let mut want = xs.clone();
            for row in want.chunks_exact_mut(n) {
                t.apply_reference(row).unwrap();
            }
            let mut mats = HadamardMatrices::new(&d);
            for exec in [HadamardExec::Host, HadamardExec::Dense] {
                let p = PreparedTransform::new(&t, n, exec, &mut mats).unwrap();
                let x = Tensor::<2>::from_data(TensorData::new(xs.clone(), [3, n]), &d);
                let got = apply(x, &t, &p)
                    .unwrap()
                    .into_data()
                    .try_into_vec::<f32>()
                    .unwrap();
                for (a, b) in got.iter().zip(&want) {
                    assert!((a - b).abs() < 1e-5, "{exec:?}: {a} vs {b}");
                }
            }
        }
    }

    #[test]
    fn bad_transforms_are_errors() {
        let t = |block, signs: Option<Vec<f32>>, perm| InputTransform::Hadamard {
            block,
            signs,
            grouped_perm: perm,
        };
        assert!(validate_transform(&t(8, None, None), 12).is_err());
        assert!(validate_transform(&t(6, None, None), 12).is_err());
        assert!(validate_transform(&t(0, None, None), 0).is_err());
        assert!(validate_transform(&t(4, Some(vec![1.0; 3]), None), 8).is_err());
        assert!(validate_transform(&t(4, Some(vec![0.5; 8]), None), 8).is_err());
        assert!(validate_transform(&t(4, None, Some((2, 2, 3))), 8).is_err());
        assert!(validate_transform(&t(4, None, Some((2, 2, 2))), 8).is_ok());
        let d = dev();
        let x = Tensor::<2>::from_data(TensorData::new(vec![0.0f32; 12], [1, 12]), &d);
        assert!(apply_host(x, &t(8, None, None)).is_err());
    }
}
