// SPDX-License-Identifier: Apache-2.0

//! M1-22 (H). Adapters split, reshape, transpose, permute.

use crate::adapter::is_plain;
use crate::expr::eval_str;
use crate::limits::Limits;
use crate::resolved::{Env, TensorTy, Val};
use crate::schema::Adapter;
use konyok_core::{Error, Result};

/// Evaluate one expression text to a positive integer (`> 0`).
fn pos_int(text: &str, env: &dyn Env) -> Result<u64> {
    match eval_str(text, env, &Limits::DEFAULT)? {
        Val::Int(v) if v > 0 => Ok(v as u64),
        other => Err(Error::Format(format!(
            "expression {text:?} must be a positive integer, got {other:?}"
        ))),
    }
}

/// M1-22. `ty` after `a` (only the four arms below; others → `Error::Internal`).
/// `rank` = `ty.shape.len()`; the innermost dim is the last; "plain" = [`super::is_plain`].
/// * `split { axis, sizes, take }`: `axis < rank`; each size evaluated
///   ([`crate::expr::eval_str`], `env`) to an `Int` > 0; their checked sum must equal
///   `shape[axis]`; `take < sizes.len()`; splitting the innermost dim needs a plain type (block
///   formats run along it); result: `shape[axis] = sizes[take]`, same type.
/// * `reshape(dims)`: each evaluated to an `Int` > 0; checked product equal to the element
///   count; for a non-plain type the new innermost dim must be a multiple of its block size
///   (`konyok_quant::format_for_ggml(ty)?.block_elems()`; unknown format → `Unsupported`).
/// * `transpose(true)`: rank 2 and plain; dims swapped. `transpose(false)`: unchanged.
/// * `permute(p)`: `p` a permutation of `0..rank`; non-plain only if `p` is the identity;
///   result `shape[k] = old[p[k]]`.
///
/// Errors are `Error::Format` unless stated.
pub fn ty_after_a(ty: &TensorTy, a: &Adapter, env: &dyn Env) -> Result<TensorTy> {
    let rank = ty.shape.len();
    let plain = is_plain(ty.ggml);
    match a {
        Adapter::Split { axis, sizes, take } => {
            let axis = *axis as usize;
            if axis >= rank {
                return Err(Error::Format(format!(
                    "split axis {axis} out of rank {rank}"
                )));
            }
            if axis + 1 == rank && !plain {
                return Err(Error::Format(
                    "split of the innermost dim needs a plain type".into(),
                ));
            }
            let vals = sizes
                .iter()
                .map(|s| pos_int(&s.0, env))
                .collect::<Result<Vec<u64>>>()?;
            let mut sum: u64 = 0;
            for v in &vals {
                sum = sum
                    .checked_add(*v)
                    .ok_or_else(|| Error::Format("split sizes overflow".into()))?;
            }
            if sum != ty.shape[axis] {
                return Err(Error::Format(format!(
                    "split sizes sum {sum} != dim {} ({})",
                    axis, ty.shape[axis]
                )));
            }
            let take = *take as usize;
            if take >= vals.len() {
                return Err(Error::Format(format!("split take {take} out of range")));
            }
            let mut shape = ty.shape.clone();
            shape[axis] = vals[take];
            Ok(TensorTy {
                shape,
                ggml: ty.ggml,
            })
        }
        Adapter::Reshape(dims) => {
            let new = dims
                .iter()
                .map(|s| pos_int(&s.0, env))
                .collect::<Result<Vec<u64>>>()?;
            let count = ty
                .shape
                .iter()
                .try_fold(1u64, |acc, d| acc.checked_mul(*d))
                .ok_or_else(|| Error::Format("element count overflow".into()))?;
            let product = new
                .iter()
                .try_fold(1u64, |acc, d| acc.checked_mul(*d))
                .ok_or_else(|| Error::Format("reshape product overflow".into()))?;
            if product != count {
                return Err(Error::Format(format!(
                    "reshape to {product} elements, tensor has {count}"
                )));
            }
            if let Some(last) = new.last()
                && !plain
            {
                let block = konyok_quant::format_for_ggml(ty.ggml)?.block_elems() as u64;
                if last % block != 0 {
                    return Err(Error::Format(format!(
                        "reshape innermost dim {last} not a multiple of block {block}"
                    )));
                }
            }
            Ok(TensorTy {
                shape: new,
                ggml: ty.ggml,
            })
        }
        Adapter::Transpose(on) => {
            if !*on {
                return Ok(ty.clone());
            }
            if rank != 2 || !plain {
                return Err(Error::Format(
                    "transpose needs a rank-2 plain tensor".into(),
                ));
            }
            Ok(TensorTy {
                shape: vec![ty.shape[1], ty.shape[0]],
                ggml: ty.ggml,
            })
        }
        Adapter::Permute(p) => {
            let mut seen = vec![false; rank];
            let valid = p.len() == rank
                && p.iter().all(|&i| {
                    let i = i as usize;
                    if i < rank && !seen[i] {
                        seen[i] = true;
                        true
                    } else {
                        false
                    }
                });
            if !valid {
                return Err(Error::Format(format!(
                    "permute {p:?} is not a permutation of 0..{rank}"
                )));
            }
            let identity = p.iter().enumerate().all(|(k, &i)| k == i as usize);
            if !plain && !identity {
                return Err(Error::Format(
                    "permute of a non-plain tensor must be the identity".into(),
                ));
            }
            let shape = p.iter().map(|&i| ty.shape[i as usize]).collect();
            Ok(TensorTy {
                shape,
                ggml: ty.ggml,
            })
        }
        _ => Err(Error::Internal(format!(
            "ty_after_a called with a non-a adapter: {a:?}"
        ))),
    }
}
